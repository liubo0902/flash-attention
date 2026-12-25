from measure import *
import gc
card=int(os.environ['CUDA_VISIBLE_DEVICES'])
cases={}
for p in ('combined','r3','guard','ab3'):
    for r in json.load(open(p+'.json')):
        cases.setdefault(r['case'],set()).update(r['modes'])
for mode in sorted(set().union(*cases.values())):
    switch(mode)
    build(allcases[next(n for n, m in cases.items() if mode in m)])[2]()
torch.cuda.synchronize()
def fresh(row,mode):
    switch(mode)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    args,dy,step,f,b=build(row)
    torch.cuda.synchronize()
    start=torch.cuda.memory_allocated()
    req=torch.cuda.memory_stats().get("requested_bytes.all.current",0)
    torch.cuda.reset_peak_memory_stats()
    z=step()
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated()-start
    requested=torch.cuda.memory_stats().get("requested_bytes.all.peak",0)-req
    return peak,requested
for i,(name,modes) in enumerate(cases.items()):
    if i%3!=card:continue
    for mode in sorted(modes):
        m=fresh(allcases[name],mode)
        if name.startswith('r') or name.startswith('guard'):
            assert m==fresh(allcases[name],mode),(name,mode)
        print(json.dumps(dict(case=name,mode=mode,card=card,allocated_bytes=m[0],requested_bytes=m[1])),flush=True)
