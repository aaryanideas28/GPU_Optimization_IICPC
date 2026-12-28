import shutil, re
f="/kaggle/working/work/sub1/backbone_exp.py"
src=open(f).read()
if "FP16_LINEAR" not in src:
    shutil.copy(f, "/kaggle/working/keep/backbone_before_fp16.py")
    src=src.replace("F.linear(", "lin(")
    helper='''
FP16_LINEAR=False
_half={}
def lin(x, W):
    if not FP16_LINEAR:
        return F.linear(x, W)
    if id(W) not in _half:                  # convert each weight only once
        _half[id(W)]=(W, W.half())
    return F.linear(x.half(), _half[id(W)][1]).to(x.dtype)
'''
    src,n=re.subn(r"^GROUPED\s*=.*$", lambda m: m.group(0)+helper, src, count=1, flags=re.M)
    assert n==1, "GROUPED line not found"
    open(f,"w").write(src)
    print("patched")
