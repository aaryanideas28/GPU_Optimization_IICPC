import sys, torch, re
H="/kaggle/input/datasets/aaryanjohri/iicpc-handout"; S="/kaggle/working/work/sub1"
sys.path[:0]=[H,S]
src=open(S+"/backbone_exp.py").read()
if "GROUPED" not in src:
    src=src.replace("class GraphBackbone","GROUPED=False\n\ndef _grouped(q,k,v,mask,scale):\n    B,HQ,_,D=q.shape; HK=k.shape[1]\n    s=(q.view(B,HK,HQ//HK,D)@k.transpose(-1,-2))*scale\n    s=s.masked_fill(~mask,float('-inf'))\n    return (s.softmax(-1)@v).view(B,HQ,1,D)\n\n\nclass GraphBackbone",1)
    src=src.replace("        out = F.scaled_dot_product_attention(q, e.cache.k[i]","        if GROUPED:\n            out = _grouped(q, e.cache.k[i], e.cache.v[i], e.mask, d.head_dim ** -0.5)\n        else:\n          out = F.scaled_dot_product_attention(q, e.cache.k[i]",1)
    src=src.replace("                                             enable_gqa=True, scale=d.head_dim ** -0.5)","                                             enable_gqa=True, scale=d.head_dim ** -0.5)",1)
    open(S+"/backbone_exp.py","w").write(src)
import backbone_exp
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights
p=model_path(); w=load_weights(p); d=load_dims(p); sub=load_submission(S)
B,P,ML=64,32,1056
torch.manual_seed(0); ids=torch.randint(0,1000,(B,P),device="cuda")
toks=[torch.randint(0,1000,(B,),device="cuda") for _ in range(30)]
res={}
for mode in (False,True):
    backbone_exp.GROUPED=mode
    bb=sub.backbone({k:v.clone() for k,v in w.items()},d)
    with torch.no_grad():
        bb.prefill(ids,ML); outs=[]; ts=[]
        for i,t in enumerate(toks):
            a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
            a.record(); o=bb.decode(t); b.record(); torch.cuda.synchronize()
            outs.append(o.float()); ts.append(a.elapsed_time(b))
    ts=sorted(ts[5:]); res[mode]=(outs,ts)
    print(f"GROUPED={mode}: median {ts[len(ts)//2]:.1f} ms  min {ts[0]:.1f} max {ts[-1]:.1f}")
    del bb; torch.cuda.empty_cache()
o0,o1=res[False][0],res[True][0]
rel=max(((a-b).norm()/a.norm()).item() for a,b in zip(o0,o1))
agree=sum((a.argmax(-1)==b.argmax(-1)).float().mean().item() for a,b in zip(o0,o1))/len(o0)
print(f"max rel logit diff {rel:.2e}  argmax agreement {agree*100:.2f}%")
