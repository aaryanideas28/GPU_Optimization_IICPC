f="/kaggle/working/work/sub1/backbone_exp.py"
src=open(f).read()
old="logits = m.forward(input_ids, c, self.slots)[:, -1]"
new="logits = (_prefill_fwd(m, input_ids, c, self.slots) if PREFILL_OWN else m.forward(input_ids, c, self.slots))[:, -1]"
code='''

PREFILL_OWN=False

@torch.no_grad()
def _prefill_fwd(m, ids, cache, slots):
    d=m.dims; B,T=ids.shape
    h=F.embedding(ids, m.embed)
    pos=torch.arange(T, device=m.device, dtype=torch.float)
    freqs=pos[:,None]*m.inv_freq[None]
    emb=torch.cat((freqs,freqs),dim=-1)
    cos,sin=emb.cos().to(m.dtype), emb.sin().to(m.dtype)
    c,s=cos[None,None], sin[None,None]; rd=d.rotary_dim
    for i,L in enumerate(m.layers):
        x=rmsnorm_zc(h, L["in_norm"], d.eps)
        if L["type"]=="linear_attention":
            qkv,z,b,a=(lin(x,L[n]) for n in ("qkv","z","b","a"))
            qkv,cache.conv[i]=slots.conv1d_prefill(qkv, L["conv_w"])
            o,cache.ssm[i]=slots.gdn_prefill(qkv.contiguous(), a, b, L["A_log"], L["dt_bias"])
            y=slots.gated_rmsnorm(o.reshape(-1,d.lin_dv).contiguous(), z.reshape(-1,d.lin_dv), L["norm_w"], d.eps)
            x=lin(y.reshape(B,T,-1), L["out"])
        else:
            q,gate=lin(x,L["q"]).view(B,T,d.n_heads,2*d.head_dim).chunk(2,dim=-1)
            gate=gate.reshape(B,T,-1)
            q=rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1,2)
            k=rmsnorm_zc(lin(x,L["k"]).view(B,T,d.n_kv_heads,d.head_dim), L["k_norm"], d.eps).transpose(1,2)
            v=lin(x,L["v"]).view(B,T,d.n_kv_heads,d.head_dim).transpose(1,2)
            q=torch.cat((q[...,:rd]*c+rotate_half(q[...,:rd])*s, q[...,rd:]),dim=-1)
            k=torch.cat((k[...,:rd]*c+rotate_half(k[...,:rd])*s, k[...,rd:]),dim=-1)
            cache.k[i][:,:,:T]=k; cache.v[i][:,:,:T]=v
            out=F.scaled_dot_product_attention(q, cache.k[i][:,:,:T], cache.v[i][:,:,:T],
                    is_causal=True, enable_gqa=True, scale=d.head_dim**-0.5)
            x=lin(out.transpose(1,2).reshape(B,T,-1)*torch.sigmoid(gate), L["o"])
        h=h+x
        x=rmsnorm_zc(h, L["post_norm"], d.eps)
        h=h+lin(F.silu(lin(x,L["gate"]))*lin(x,L["up"]), L["down"])
    h=rmsnorm_zc(h, m.final_norm, d.eps)
    cache.length+=T
    return lin(h[:,-1:], m.embed)
'''
if "PREFILL_OWN" not in src:
    assert old in src, "prefill line not found"
    open(f,"w").write(src.replace(old,new)+code)
    print("patched")
