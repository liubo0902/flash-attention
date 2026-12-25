from pathlib import Path as P
import concurrent.futures as cf
import subprocess as sp
import shlex,sys,time,hashlib
d=P.cwd()
h=d/'head'
t,=(h/'hopper/build').glob('temp*')
cmds=[shlex.split(c) for c in sp.check_output(['ninja','-t','commands'],cwd=t,text=True).splitlines()]
link,=[shlex.split(c) for c in (h/'build2.log').read_text().splitlines() if ' -shared ' in c and 'flash_api.o' in c]
api='flash_api.o'
bwd='flash_bwd_hdim256_bf16_sm80.o'
def prepare(v):
    src=v if v in ('upstream','optfull','finalbase') else 'head'
    dst=d/v
    (dst/'obj').mkdir(parents=True,exist_ok=True)
    out=dst/'obj'
    def run(x):
        f=P(x[x.index('-o')+1])
        if f.name!=api and (src!= 'head' or f.name!=bwd):return
        obj=out/f.name
        oldh=str(h/'hopper'); newh=str(dst/'hopper')
        args=[a.replace(str(t),str(out)).replace(oldh,newh) for a in x]
        (out/'instantiations').mkdir(exist_ok=True)
        if f.name==api:
            c=dst/'hopper/flash_api.cpp'
            new=out/'namespace.cpp'
            s=c.read_text()
            assert s.count('(flash_attn_3,')>=2
            new.write_text(s.replace('(flash_attn_3,','(flash_attn_3_'+v+','))
            args[args.index(str(c))]=str(new)
        print(v,f.name,'start',time.ctime(),flush=True)
        with (out/(f.name+'.log')).open('w') as log:
            sp.run(args,cwd=out,check=True,stdout=log,stderr=sp.STDOUT)
        print(v,f.name,'done',time.ctime(),flush=True)
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(run,cmds))
    if src!='head':
        for i in range(600):
            if (dst/'lib/flash_attn_3/_C.abi3.so').exists():break
            time.sleep(1)
    def locate(o):
        f=P(o)
        if f.name==api or (src=='head' and f.name==bwd):
            return str(out/f.relative_to(t))
        if src!='head':
            a,=(dst/'hopper/build').glob('temp*')
            return str(a/f.relative_to(t))
        return o
    newlink=[locate(a) if a.endswith('.o') else a for a in link]
    so=dst/'alias.so'
    newlink[newlink.index('-o')+1]=str(so)
    sp.run(newlink,cwd=dst,check=True)
    (dst/'sha').write_text(hashlib.file_digest(so.open('rb'),'sha256').hexdigest()+'  '+str(so)+'\n')
    print(v,'linked',time.ctime(),flush=True)
with cf.ThreadPoolExecutor(8) as p:list(p.map(prepare,sys.argv[1:]))
