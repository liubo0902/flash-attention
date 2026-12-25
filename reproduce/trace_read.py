import sqlite3,statistics,csv
from cases import *
z=sqlite3.connect('file:results/trace.sqlite?mode=ro',uri=True)
q=list(z.execute('select s.value, gridX, gridY, gridZ, blockX, registersPerThread, dynamicSharedMemory, end-start from HGPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName order by k.start'))
m=[i for i,x in enumerate(q) if 'sin_kernel' in x[0]]
names=replay+[allcases[k] for k in ('pack1','raw1','gqa4k','mha8k')]
assert len(m)==4*len(names)
out=[]
for i,x in enumerate(names):
    for j,v in enumerate(['44a2465','82bfab0','cf4e06a']):
        a,b=m[4*i+j:4*i+j+2]
        r=q[a+1:b]
        assert len(r)%3==0
        main=[u for u in r if 'CollectiveMainloopBwdSm80<' in u[0]]
        assert len(main)==3 and len(set(u[0] for u in main))==1
        u=main[0]
        sig=u[0].split('>, flash::CollectiveEpilogue')[0]
        reverse=sig.endswith('true') if j>0 else False
        if i<12 and j==2: assert reverse
        out.append(dict(case=x['name'],sha=v,kernels_per_backward=len(r)//3,main_median_us=round(statistics.median(r[-1]for r in main)/1.e3,3),grid=str(tuple(u[1:4])),threads=u[4],regs=u[5],smem=u[6],reverse_q=reverse,main_kernel=u[0].split('>(')[0]))
with open('docs/asys.csv','w',newline='')as f:
    w=csv.DictWriter(f,lineterminator="\n", fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(len(out),'profile rows',sum(row['reverse_q']for row in out[:36] if row['sha']=='cf4e06a'),'reverse Q')
