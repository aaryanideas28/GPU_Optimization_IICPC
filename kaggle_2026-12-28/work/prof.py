import sys, torch
H="/kaggle/input/datasets/aaryanjohri/iicpc-handout"; S="/kaggle/working/work/sub1"
sys.path[:0]=[H,S]
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights
p=model_path(); w=load_weights(p); d=load_dims(p)
sub=load_submission(S)
bb=sub.backbone({k:v.clone() for k,v in w.items()},d)
B,P,ML=64,32,1056
ids=torch.randint(0,1000,(B,P),device="cuda")
with torch.no_grad():
    lg=bb.prefill(ids,ML)
    tok=lg.argmax(-1)
    for _ in range(5): tok=bb.decode(tok).argmax(-1)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    ev=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(20)]
    for a,b in ev:
        a.record(); tok=bb.decode(tok).argmax(-1); b.record()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    t=sorted(a.elapsed_time(b) for a,b in ev)
    print(f"decode step ms: median {t[10]:.1f} min {t[0]:.1f} max {t[-1]:.1f}")
