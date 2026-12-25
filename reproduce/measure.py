"""Use live public autograd for the full backward. Run from a fresh process per suite."""
from pathlib import Path
import os,sys,json,itertools,statistics,random,hashlib,time
import torch
from flash_attn_3 import _C
import flash_attn_interface as fa
from cases import *
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
root=Path.cwd()
assert Path(_C.__file__).resolve().is_relative_to(root/'head/lib')
libs={'head':torch.ops.flash_attn_3}
def load(tag):
    if tag in libs:return
    f=root/tag/'alias.so'
    assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==(root/tag/'sha').read_text().split()[0]
    torch.ops.load_library(str(f))
    libs[tag]=getattr(torch.ops,'flash_attn_3_'+tag)
    assert str(libs[tag].bwd.default._schema).split('::')[1]==str(libs['head'].bwd.default._schema).split('::')[1]
def switch(key):
    a=key.split('/')
    name=a[0] if a[0] in ['baseline','upstream','head','optfull','early','each','lookup','finalbase'] else 'probe'
    load(name)
    mode=a[-1] if name in ['probe','early','each','lookup'] else 'auto'
    if os.getenv('SWA_TEST')!=mode:os.environ['SWA_TEST']=mode
    fa.flash_attn_3_cuda=libs[name]
def eq(a,b):
    return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
def build(x):
    torch.manual_seed(317)
    typ=torch.float16 if x['dtype']=='fp16' else torch.bfloat16
    def rand(l,h):
        sz=(sum(l),) if x['packed'] else (len(l),l[0])
        return torch.randn(*sz,h,256,dtype=typ,device='cuda',requires_grad=True)
    def cu(l):
        return torch.tensor(list(itertools.accumulate(l,initial=0)),dtype=torch.int32,device='cuda')
    q,k= x['q'],x['k']
    qkv=rand(q,x['h']),rand(k,x['g']),rand(k,x['g'])
    dy=torch.randn_like(qkv[0])
    args=(cu(q),cu(k),max(q),max(k)) if x['packed'] else ()
    fn=fa.flash_attn_varlen_func if x['packed'] else fa.flash_attn_func
    def fwd():
        return fn(*qkv,*args,deterministic=True,causal=False,num_splits=1,window_size=tuple(x['w']),return_attn_probs=True)
    def bwd(z):
        return torch.autograd.grad(z,qkv,dy,retain_graph=True)
    def step():
        o,l=fwd()
        return o,l,*bwd(o)
    return qkv,dy,step,fwd,bwd
def reference(x,qkv,dy):
    h,g=x['h'],x['g']
    a,b,c=[v.detach().reshape(-1,v.shape[-2],256).float() for v in qkv]
    oq=torch.zeros_like(a)
    ga,gb,gc=[torch.zeros_like(z) for z in (a,b,c)]
    udy=dy.reshape_as(a).float()
    lref=torch.full((h,len(a)),-torch.inf,device='cuda')
    live=torch.zeros(len(a),dtype=torch.bool,device='cuda')
    io=jo=0
    for rows,cols in zip(x['q'],x['k']):
        left,right=x['w']
        for i in range(0,rows,512):
            end=min(rows,i+512)
            j=max(0,i+cols-rows-left) if left>=0 else 0
            stop=min(cols,end+cols-rows+right) if right>=0 else cols
            if stop<=j:continue
            d=torch.arange(j,stop,device='cuda')[None,:]-torch.arange(i,end,device='cuda')[:,None]-(cols-rows)
            keep=torch.ones_like(d,dtype=torch.bool)
            if left>=0:keep&=d>=-left
            if right>=0:keep&=d<=right
            vq=slice(io+i,io+end);vk=slice(jo+j,jo+stop)
            valid=keep.any(-1);live[vq]=valid
            X,Y,Z=[t.transpose(0,1).detach().requires_grad_() for t in (a[vq],b[vk],c[vk])]
            scores=(torch.bmm(X,Y.repeat_interleave(h//g,0).transpose(1,2))*(1/16)).masked_fill(~keep,-torch.inf)
            lref[:,vq]=scores.detach().logsumexp(-1)
            prob=scores.masked_fill(~valid[:,None],0).softmax(-1).masked_fill(~keep,0)
            o=torch.bmm(prob,Z.repeat_interleave(h//g,0)).transpose(0,1)
            gx,gy,gz=torch.autograd.grad(o,(X,Y,Z),udy[vq])
            ga[vq]=gx.transpose(0,1);gb[vk]+=gy.transpose(0,1);gc[vk]+=gz.transpose(0,1)
            oq[vq]=o.detach()
            del X,Y,Z,scores,prob,o,gx,gy,gz
        io+=rows;jo+=cols
    def errors(t):
        lse=t[1] if x['packed'] else t[1].transpose(0,1).reshape(h,-1)
        assert torch.all(t[0].reshape_as(a)[~live]==0) and torch.all(t[2].reshape_as(a)[~live]==0)
        def rel(u,v):
            return float((u.float().reshape_as(v)-v).norm()/v.norm().clamp_min(1.e-12))
        r=[rel(u,v) for u,v in zip((t[0],lse[:,live],*t[2:]),(oq,lref[:,live],ga,gb,gc))]
        assert all(y<=tol for y,tol in zip(r,[.01,2.e-5,.01,.01,.01])),(x['name'],r)
        return r
    return errors
def ahead():
    # Queue work outside the event interval. This keeps a fast kernel
    # from starving on Python dispatch while the batch is submitted.
    if ahead.pair is None:
        a=torch.full((8192,8192),.0001,dtype=torch.bfloat16,device='cuda')
        ahead.pair=(a,torch.empty_like(a))
    a,b=ahead.pair
    torch.mm(a,a,out=b)
ahead.pair=None
def one(x,modes,n,rep,checks=3):
    for m in modes:switch(m)
    qkv,dy,step,fwd,bwd=build(x)
    torch.cuda.synchronize()
    err=reference(x,qkv,dy)
    rec={}
    saved=None
    for m in modes:
        print('CHECK',x['name'],m,file=sys.stderr,flush=True)
        switch(m)
        step()
        torch.cuda.synchronize()
        before=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        actual=step()
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated()-before
        e=err(actual)
        bits=[all(eq(a,b) for a,b in zip(actual,step())) for _ in range(checks)]
        if m!='upstream':assert all(bits),(x['name'],m,bits)
        if saved is None:saved=[t.detach() for t in actual]
        same=[eq(a,b) for a,b in zip(actual,saved)]
        assert all(same[:2])
        rec[m]=dict(peak=peak,fp32=e,bits=bits,same_as_first=same,times=[])
        del actual
    del err,saved
    switch(modes[0])
    z,_=fwd()
    for m in modes:
        switch(m)
        for _ in range(6): bwd(z)
    ev=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    for r in range(n):
        a=r//2%len(modes)
        seq=modes[a:]+modes[:a]
        for m in (seq if r%2==0 else seq[::-1]):
            switch(m)
            bwd(z)
            if os.getenv('PREQUEUE')=='1':ahead()
            ev[0].record()
            for j in range(rep):bwd(z)
            ev[1].record()
            ev[1].synchronize()
            rec[m]['times'].append(ev[0].elapsed_time(ev[1])*1000/rep)
    for m in modes:rec[m]['us']=statistics.median(rec[m]['times'])
    return dict(case=x,modes=rec,n=n,rep=rep,card=os.environ['CUDA_VISIBLE_DEVICES'])
def route(x,m):
    switch(m)
    print('ROW',x['name'],m,file=sys.stderr,flush=True)
    build(x)[2]()
    torch.cuda.synchronize()
if __name__=='__main__':
    run=sys.argv[1]
    card=int(os.environ['CUDA_VISIBLE_DEVICES'])
    print('DEVICE',torch.cuda.get_device_name(),torch.__version__,torch.cuda.get_device_properties(0).multi_processor_count,file=sys.stderr)
    if run=='abtrace3':
        os.environ['SWA_TRACE']='1'
        for j in json.load(open('ab3.json')):
            for m in j['modes'][1:3]:route(allcases[j['case']],m)
    else:
        jobs=json.load(open(run+'.json'))
        for i,j in enumerate(jobs):
            if card not in j['cards']:continue
            out=one(allcases[j['case']],j['modes'],j['n'],j['rep'],j.get('checks',3))
            out['id']=j.get('id',run)
            print(json.dumps(out),flush=True)
