import sys, os, time, torch
H="/kaggle/input/datasets/aaryanjohri/iicpc-handout"; S="/kaggle/working/work/sub_attn"
sys.path[:0]=[H,S]
import backbone_exp
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights
backbone_exp.GROUPED=True
backbone_exp.FP16_LINEAR=os.environ.get("FP16")=="1"
p=model_path(); bb=load_submission(S).backbone(load_weights(p), load_dims(p))
B,P=int(os.environ.get("B",4)), int(os.environ.get("P",1024))
torch.manual_seed(0); ids=torch.randint(0,1000,(B,P),device="cuda")

def run():
    torch.cuda.synchronize(); t=time.perf_counter()
    bb.prefill(ids, P+32); torch.cuda.synchronize()
    return (time.perf_counter()-t)*1000

with torch.no_grad():
    for _ in range(3): run()                      # warm-up
    print(f"B={B} P={P} untraced ms:", [round(run(),1) for _ in range(5)])
    torch.cuda.cudart().cudaProfilerStart()       # begin trace
    with torch.autograd.profiler.emit_nvtx():     # label each PyTorch op
        torch.cuda.nvtx.range_push("PREFILL"); run(); torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
