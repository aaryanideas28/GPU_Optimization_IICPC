import sys, json, collections, torch
sys.dont_write_bytecode=True
import torch.nn.functional as F
from torch.profiler import profile, record_function, ProfilerActivity as A
src=open('prof_prefill.py').read().split('def run():')[0]
exec(src)   # same setup as the profiler
print("layer types:", collections.Counter(L["type"] for L in bb.model.layers))
def wrap(name):
    orig=getattr(F,name)
    def f(*a,**k):
        c=sys._getframe(1)
        tag=f"SRC {name} {c.f_code.co_filename.split('/')[-1]}:{c.f_lineno} {[str(x.dtype) for x in a[:3]]}"
        if name=="scaled_dot_product_attention":
            print(tag,[tuple(x.shape) for x in a[:3]],"absmax",[round(x.abs().max().item(),1) for x in a[:3]])
        with record_function(tag): return orig(*a,**k)
    setattr(F,name,f)
with torch.no_grad():
    bb.prefill(ids,P+32)   # warm-up
    wrap("linear"); wrap("scaled_dot_product_attention")
    with profile(activities=[A.CPU,A.CUDA], record_shapes=True) as pr:
        bb.prefill(ids,P+32); torch.cuda.synchronize()
pr.export_chrome_trace('/tmp/t.json')
ev=json.load(open('/tmp/t.json'))['traceEvents']
rt={e['args']['correlation']:e for e in ev if e.get('cat')=='cuda_runtime'}
ops=[e for e in ev if e.get('cat') in ('cpu_op','user_annotation')]
out=collections.Counter(); ms=collections.Counter()
for k in ev:
    if k.get('cat')!='kernel' or 'sgemm' not in k['name']: continue
    r=rt[k['args']['correlation']]
    chain=sorted([o for o in ops if o['tid']==r['tid'] and o['ts']<=r['ts']<=o['ts']+o['dur']],key=lambda o:o['ts'])
    path=" > ".join(o['name'] for o in chain)
    leaf=chain[-1].get('args',{}) if chain else {}
    key=(k['name'],path,str(leaf.get('Input type')),str(leaf.get('Input Dims')))
    out[key]+=1; ms[key]+=k['dur']/1000
for key,n in out.items(): print(f"\n{n} calls, {ms[key]:.1f} ms"); print(*key,sep="\n  ")
