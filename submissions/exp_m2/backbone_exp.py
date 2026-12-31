import types
import torch
import torch.nn.functional as F
from gdnbench.backbone import SlotBackbone
from gdnbench.model import rmsnorm_zc, rotate_half


GROUPED=True
FP16_LINEAR=True
_half={}
def lin(x, W):
    if not FP16_LINEAR:
        return F.linear(x, W)
    if id(W) not in _half:                  # convert each weight only once
        _half[id(W)]=(W, W.half())
    return F.linear(x.half(), _half[id(W)][1]).to(x.dtype)


def linh(xh, W, dt):
    if id(W) not in _half:
        _half[id(W)]=(W, W.half())
    return F.linear(xh, _half[id(W)][1]).to(dt)


def linf(xh, W):
    if id(W) not in _half:
        _half[id(W)]=(W, W.half())
    return F.linear(xh, _half[id(W)][1])


def _grouped(q,k,v,mask,scale):
    B,HQ,_,D=q.shape; HK=k.shape[1]
    s=(q.view(B,HK,HQ//HK,D)@k.transpose(-1,-2))*scale
    s=s.masked_fill(~mask,float('-inf'))
    return (s.softmax(-1)@v).view(B,HQ,1,D)


def _gdn_fp16(self, i, L, x, cache, slots, decode):
    d = self.dims
    B, T, _ = x.shape
    xh = x.half(); qkv = linh(xh, L["qkv"], x.dtype); z = linh(xh, L["z"], x.dtype); b = linh(xh, L["b"], x.dtype); a = linh(xh, L["a"], x.dtype)
    q1 = slots.conv1d_decode(qkv[:, 0].contiguous(), cache.conv[i], L["conv_w"])
    o = slots.gdn_decode(q1.contiguous(), a[:, 0].contiguous(), b[:, 0].contiguous(),
                         L["A_log"], L["dt_bias"], cache.ssm[i])
    y = slots.gated_rmsnorm(o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv), L["norm_w"], d.eps)
    return lin(y.reshape(B, T, -1), L["out"])


def _gdn_fp16(self, i, L, x, cache, slots, decode):
    d = self.dims
    B, T, _ = x.shape
    xh = x.half(); qkv = linh(xh, L["qkv"], x.dtype); z = linh(xh, L["z"], x.dtype); b = linh(xh, L["b"], x.dtype); a = linh(xh, L["a"], x.dtype)
    q1 = slots.conv1d_decode(qkv[:, 0].contiguous(), cache.conv[i], L["conv_w"])
    o = slots.gdn_decode(q1.contiguous(), a[:, 0].contiguous(), b[:, 0].contiguous(),
                         L["A_log"], L["dt_bias"], cache.ssm[i])
    y = slots.gated_rmsnorm(o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv), L["norm_w"], d.eps)
    return lin(y.reshape(B, T, -1), L["out"])


class GraphBackbone(SlotBackbone):
    def __init__(self, weights, dims, slots):
        super().__init__(weights, dims, slots)
        self.ent = None
        self.model._gdn = types.MethodType(_gdn_fp16, self.model)
        self.model._gdn = types.MethodType(_gdn_fp16, self.model)

    def prefill(self, input_ids, max_len):
        m = self.model
        B = input_ids.shape[0]
        key = (B, max_len)
        if self.ent is None or self.ent.key != key:
            self.ent = None
            self.cache = None
            torch.cuda.empty_cache()
            e = types.SimpleNamespace(key=key, cache=m.new_cache(B, max_len), graph=None, conv={}, ssm={})
            e.tok = torch.zeros(B, dtype=torch.long, device=m.device)
            e.pos = torch.zeros(1, dtype=torch.long, device=m.device)
            e.ar = torch.arange(max_len, device=m.device)
            self.ent = e
        e = self.ent
        c = e.cache
        c.length = 0
        logits = (_prefill_fwd(m, input_ids, c, self.slots) if PREFILL_OWN else m.forward(input_ids, c, self.slots))[:, -1]
        for i in list(c.conv):
            if i in e.conv:
                e.conv[i].copy_(c.conv[i])
                e.ssm[i].copy_(c.ssm[i])
            else:
                e.conv[i], e.ssm[i] = c.conv[i], c.ssm[i]
            c.conv[i], c.ssm[i] = e.conv[i], e.ssm[i]
        self.cache = c
        return logits

    @torch.no_grad()
    def decode(self, input_ids):
        e = self.ent
        c = e.cache
        e.tok.copy_(input_ids)
        e.pos.fill_(c.length)
        if e.graph is None:
            self._capture(e)
        e.graph.replay()
        c.length += 1
        return e.out.clone()

    @torch.no_grad()
    def _capture(self, e):
        snap = {i: (e.conv[i].clone(), e.ssm[i].clone()) for i in e.conv}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step(e)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            e.out = self._step(e)
        e.graph = g
        for i, (a, b) in snap.items():
            e.conv[i].copy_(a)
            e.ssm[i].copy_(b)

    def _step(self, e):
        m = self.model
        d = m.dims
        h = F.embedding(e.tok[:, None], m.embed)
        freqs = e.pos.float()[:, None] * m.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        e.cos, e.sin = emb.cos().to(m.dtype), emb.sin().to(m.dtype)
        e.mask = (e.ar <= e.pos)[None, None, None, :]
        for i, L in enumerate(m.layers):
            r = h
            x = rmsnorm_zc(h, L["in_norm"], d.eps)
            if L["type"] == "linear_attention":
                x = m._gdn(i, L, x, e.cache, self.slots, True)
            else:
                x = self._attn(i, L, x, e)
            h = r + x
            r = h
            x = rmsnorm_zc(h, L["post_norm"], d.eps)
            xh = x.half(); x = linf(F.silu(linf(xh, L["gate"])) * linf(xh, L["up"]), L["down"]).to(x.dtype)
            h = r + x
        h = rmsnorm_zc(h, m.final_norm, d.eps)
        return lin(h, m.embed)[:, 0]

    def _attn(self, i, L, x, e):
        d = self.model.dims
        B = x.shape[0]
        xh = x.half(); qg = linh(xh, L["q"], x.dtype).view(B, 1, d.n_heads, 2 * d.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(B, 1, -1)
        q = rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1, 2)
        k = rmsnorm_zc(linh(xh, L["k"], x.dtype).view(B, 1, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps).transpose(1, 2)
        v = linh(xh, L["v"], x.dtype).view(B, 1, d.n_kv_heads, d.head_dim).transpose(1, 2)
        rd = d.rotary_dim
        c, s = e.cos[None, None], e.sin[None, None]
        q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
        k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
        e.cache.k[i].index_copy_(2, e.pos, k)
        e.cache.v[i].index_copy_(2, e.pos, v)
        if GROUPED:
            out = _grouped(q, e.cache.k[i], e.cache.v[i], e.mask, d.head_dim ** -0.5)
        else:
          out = F.scaled_dot_product_attention(q, e.cache.k[i], e.cache.v[i], attn_mask=e.mask,
                                             enable_gqa=True, scale=d.head_dim ** -0.5)
        out = out.transpose(1, 2).reshape(B, 1, -1) * torch.sigmoid(gate)
        return lin(out, L["o"])


def _causal(q,k,v,scale):
    B,HQ,T,D=q.shape; HK=k.shape[1]; G=HQ//HK
    kk=k.half().repeat_interleave(G,dim=1); vv=v.half().repeat_interleave(G,dim=1)
    o=F.scaled_dot_product_attention(q.half(), kk, vv, is_causal=True, scale=scale)
    return o.to(v.dtype)


PREFILL_OWN=True
MAX_TOKENS=32768

@torch.no_grad()
def _prefill_fwd(m, ids, cache, slots):
    d=m.dims; B,T=ids.shape
    h=F.embedding(ids, m.embed)
    pos=torch.arange(T, device=m.device, dtype=torch.float)
    freqs=pos[:,None]*m.inv_freq[None]
    emb=torch.cat((freqs,freqs),dim=-1)
    cos,sin=emb.cos().to(m.dtype), emb.sin().to(m.dtype)
    c,s=cos[None,None], sin[None,None]; rd=d.rotary_dim
    n=max(1, MAX_TOKENS//T)
    for i,L in enumerate(m.layers):
        conv,ssm=[],[]
        for j in range(0,B,n):
            hs=h[j:j+n]; Bs=hs.shape[0]
            x=rmsnorm_zc(hs, L["in_norm"], d.eps)
            if L["type"]=="linear_attention":
                qkv,z,b,a=(lin(x,L[n]) for n in ("qkv","z","b","a"))
                qkv,cv=slots.conv1d_prefill(qkv, L["conv_w"])
                o,st=slots.gdn_prefill(qkv.contiguous(), a, b, L["A_log"], L["dt_bias"])
                conv.append(cv); ssm.append(st)
                y=slots.gated_rmsnorm(o.reshape(-1,d.lin_dv).contiguous(), z.reshape(-1,d.lin_dv), L["norm_w"], d.eps)
                x=lin(y.reshape(Bs,T,-1), L["out"])
            else:
                q,gate=lin(x,L["q"]).view(Bs,T,d.n_heads,2*d.head_dim).chunk(2,dim=-1)
                gate=gate.reshape(Bs,T,-1)
                q=rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1,2)
                k=rmsnorm_zc(lin(x,L["k"]).view(Bs,T,d.n_kv_heads,d.head_dim), L["k_norm"], d.eps).transpose(1,2)
                v=lin(x,L["v"]).view(Bs,T,d.n_kv_heads,d.head_dim).transpose(1,2)
                q=torch.cat((q[...,:rd]*c+rotate_half(q[...,:rd])*s, q[...,rd:]),dim=-1)
                k=torch.cat((k[...,:rd]*c+rotate_half(k[...,:rd])*s, k[...,rd:]),dim=-1)
                cache.k[i][j:j+n,:,:T]=k; cache.v[i][j:j+n,:,:T]=v
                out=_causal(q, cache.k[i][j:j+n,:,:T], cache.v[i][j:j+n,:,:T], d.head_dim**-0.5)
                x=lin(out.transpose(1,2).reshape(Bs,T,-1)*torch.sigmoid(gate), L["o"])
            hs=hs+x
            x=rmsnorm_zc(hs, L["post_norm"], d.eps)
            xh=x.half(); h[j:j+n]=hs+linf(F.silu(linf(xh,L["gate"]))*linf(xh,L["up"]), L["down"]).to(h.dtype)
        if conv:
            cache.conv[i]=conv[0] if len(conv)==1 else torch.cat(conv)
            cache.ssm[i]=ssm[0] if len(ssm)==1 else torch.cat(ssm)
    h=rmsnorm_zc(h, m.final_norm, d.eps)
    cache.length+=T
    return lin(h[:,-1:], m.embed)
