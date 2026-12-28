import torch
import torch.nn.functional as F
torch.manual_seed(0)
x=torch.randn(4096,1024,device="cuda"); W=torch.randn(4096,1024,device="cuda")
ref=F.linear(x,W)                      # FP32 reference
for dt in (torch.bfloat16, torch.float16):
    a,b=x.to(dt),W.to(dt)
    for _ in range(5): F.linear(a,b)   # warm-up
    torch.cuda.synchronize()
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(20): y=F.linear(a,b)
    e.record(); torch.cuda.synchronize()
    err=((y.float()-ref).norm()/ref.norm()).item()
    print(dt, f"{s.elapsed_time(e)/20:.2f} ms  rel error {err:.1e}")
