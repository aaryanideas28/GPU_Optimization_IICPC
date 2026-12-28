exec(open("/kaggle/working/work/prof_prefill.py").read().split("p=model_path()")[0])
p=model_path(); w=load_weights(p); d=load_dims(p); sub=load_submission(S)

def test(own,fp16,B,P):
    backbone_exp.PREFILL_OWN=own; backbone_exp.FP16_LINEAR=fp16; backbone_exp._half.clear()
    bb=sub.backbone({k:v.clone() for k,v in w.items()},d)
    torch.manual_seed(0); ids=torch.randint(0,1000,(B,P),device="cuda")
    ts=[]
    for _ in range(6):
        torch.cuda.synchronize(); t=time.perf_counter()
        out=bb.prefill(ids,P+32); torch.cuda.synchronize()
        ts.append((time.perf_counter()-t)*1000)
    out=out.float().clone(); del bb; torch.cuda.empty_cache()
    return sorted(ts[1:])[2], out

with torch.no_grad():
    for B,P in ((1,4096),(8,512)):
        t0,ref=test(False,False,B,P)
        print(f"b{B}_t{P} original: {t0:.0f} ms")
        for name,fp16 in (("own BF16",False),("own FP16",True)):
            t,o=test(True,fp16,B,P)
            print(f"  {name}: {t:.0f} ms ({t0/t:.2f}x)  rel diff {((ref-o).norm()/ref.norm()).item():.2e}")
