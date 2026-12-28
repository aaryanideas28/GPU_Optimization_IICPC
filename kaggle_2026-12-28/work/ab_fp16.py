exec(open("/kaggle/working/work/prof_prefill.py").read().split("p=model_path()")[0])
p=model_path(); w=load_weights(p); d=load_dims(p); sub=load_submission(S)

def test(flag,B,P):
    backbone_exp.FP16_LINEAR=flag; backbone_exp._half.clear()
    bb=sub.backbone({k:v.clone() for k,v in w.items()},d)
    torch.manual_seed(0); ids=torch.randint(0,1000,(B,P),device="cuda")
    ts=[]
    for i in range(6):
        torch.cuda.synchronize(); t=time.perf_counter()
        bb.prefill(ids,P+32); torch.cuda.synchronize()
        ts.append((time.perf_counter()-t)*1000)
    out=bb.decode(ids[:,-1]).float().clone()
    print(f"  FP16={flag}: weights converted: {len(backbone_exp._half)}")
    del bb; torch.cuda.empty_cache()
    return sorted(ts[1:])[2], out

with torch.no_grad():
    for B,P in ((1,4096),(8,512)):
        t0,a=test(False,B,P); t1,b=test(True,B,P)
        print(f"b{B}_t{P}: BF16 {t0:.0f} ms, FP16 {t1:.0f} ms ({t0/t1:.2f}x) | "
              f"finite={torch.isfinite(b).all().item()} rel diff={((a-b).norm()/a.norm()).item():.2e}")
