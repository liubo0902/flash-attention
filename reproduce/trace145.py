from measure import *
markers=torch.ones((64,),device='cuda')
def go():
    for x in replay+[allcases[k] for k in ('pack1','raw1','gqa4k','mha8k')]:
        _,_,_,f,b=build(x)
        z,_=f()
        for mode in ['finalbase','head','optfull']:
            switch(mode)
            print(x['name'],mode,flush=True)
            torch.sin(markers)
            for j in range(3):b(z)
        torch.sin(markers)
for m in ('finalbase','head','optfull'):
    switch(m)
    build(replay[0])[2]()
torch.cuda.synchronize()
torch.cuda.profiler.start()
go()
torch.cuda.synchronize()
torch.cuda.profiler.stop()
