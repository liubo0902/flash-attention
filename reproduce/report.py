"""Audit timings, standalone memory readings and validation results."""
import csv,json,collections,statistics as st,hashlib
from pathlib import Path
from cases import *
src=Path("results")
out=Path("docs")
out.mkdir(exist_ok=True)
modes={'optfull':'cf4e06a','head':'82bfab0','finalbase':'44a2465','upstream':'45dfd05'}
titles={'reverse':'Reverse Q traversal','wait':'Defer dQ wait until after MMA','batch':'Batch dQ cursor updates','stripe':'Stripe Replay','raw':'Raw Replay','epilogue':'Fuse GQA dK/dV epilogue','kv_post':'Pair dK/dV postprocessing','fixed_order':'Fixed-length CTA scheduling','compact':'Compact packed K grid','packed_order':'Packed CTA scheduling','packed_io':'Fuse packed pre/postprocessing'}
def write(filename,records):
    with open(out/filename,'w',newline='')as f:
        w=csv.DictWriter(f,lineterminator="\n", fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
def read(tag):
    rows=[]
    for j in range(3):
        assert (src/tag/f'{j}.rc').read_text().strip()=='0'
        with (src/tag/f'{j}.jsonl').open()as f:
            part=list(map(json.loads,f))
            assert all(int(r['card'])==j for r in part)
            rows.extend(part)
    return rows
def pct(a,b):return (a-b)*100/a
def fmt(x):return round(x,6)
def peak(name,k):return mem[name,k]['allocated_bytes']/1048576
def mean(t,k):return st.mean(z['modes'][k]['us'] for z in t)
def case(n):return [z for z in tables['r3'] if z['case']['name']==n]
mem={(r['case'],r['mode']):r for r in read('mem')}
tables={k:read(k)for k in ('combined','r3','ab3','guard')}
loc=collections.Counter(r['assigned_to']for r in csv.DictReader(open(out/'added-lines.csv')))
assert len(mem)==630 and sum(loc.values())==1646
assert [len(b)for b in tables.values()]==[94,36,234,108]
data=[]
tagmap={'combined':'combined','r3':'replay','ab3':'ablation','guard':'neighbors'}
for suite,t in tables.items():
    for v in t:
        x=v['case']; name=x['name']; key=list(v['modes'])[0]
        assert v['case']==allcases[name]
        for k,z in v['modes'].items():
            p=mem[name,k]
            assert len(z['times'])==v['n'] and st.median(z['times'])==z['us']
            assert all(z['bits']) or k=='upstream'
            assert all(val<=tol for val,tol in zip(z['fp32'],[.01,2e-5,.01,.01,.01]))
            data.append(dict(suite=tagmap[suite],feature=v['id'] if suite=='ab3' else '',case=name,card=int(v['card']),build=modes.get(k,k),dtype=x['dtype'],layout='packed'if x['packed']else'fixed',B=len(x['q']),Hq=x['h'],Hkv=x['g'],HD=256,Q=x['q'],KV=x['k'],left=x['w'][0],right=x['w'][1],bwd_us=fmt(z['us']),peak_step_MiB=fmt(peak(name,k)),requested_step_MiB=fmt(p['requested_bytes']/1048576),memory_card=p['card'],checks=len(z['bits']),bitwise_repeat=all(z['bits']),same_as_baseline_O_LSE_dQ_dK_dV=''.join(map(str,map(int,z['same_as_first']))),**dict(zip(['rel_O','rel_LSE','rel_dQ','rel_dK','rel_dV'],z['fp32'])),groups=v['n'],reps=v['rep'],group_us=[fmt(n)for n in z['times']]))
write('measurements.csv',data)
candidate=[r for r in data if r['build']!='45dfd05']
print('Verified',len(data),len(candidate),sum(x['checks']for x in candidate),[max(x[k] for x in candidate)for k in ['rel_O','rel_LSE','rel_dQ','rel_dK','rel_dV']])
def ab(id,vals,off,on):
    a,b=mean(vals,off),mean(vals,on)
    base=mean(vals,'finalbase');auto=mean(vals,'optfull')
    d=[peak(x['case']['name'],on)-peak(x['case']['name'],off)for x in vals]
    draws=collections.defaultdict(list)
    for v in vals:draws[v['case']['name']].append(v)
    return dict(feature=titles.get(id,'All optimizations'),cases=len(draws),base_145_us=fmt(base),off=modes.get(off,off),on=modes.get(on,on),off_us=fmt(a),on_us=fmt(b),speedup_pct=fmt(pct(a,b)),mean_delta_MiB=fmt(st.mean(d)),min_delta_MiB=fmt(min(d)),max_delta_MiB=fmt(max(d)),max_peak_off_MiB=fmt(max(peak(x,off)for x in draws)),max_peak_on_MiB=fmt(max(peak(x,on)for x in draws)),wins=sum(mean(g,off)>mean(g,on)for g in draws.values()),added_lines=loc[id]if id!='total' else sum(loc.values()),auto_us=fmt(auto),on_vs_145_pct=fmt(pct(base,b)),auto_vs_145_pct=fmt(pct(base,auto)))
ablations=[]
for z in titles:
    v=[x for x in tables['ab3']if x['id']==z]
    keys=list(v[0]['modes'])
    assert all(list(x['modes'])==keys for x in v)
    ablations.append(ab(z,v,*keys[1:3]))
ablations.append(ab('total',tables['combined'],'finalbase','optfull'))
write('ablation.csv',ablations)
for r in ablations:print(r['feature'],r['cases'],*(round(r[k],3)for k in ('base_145_us','off_us','on_us','speedup_pct','mean_delta_MiB','max_delta_MiB','added_lines','wins')))
replay_data=[]
for x in replay:
    n=x['name']; v=case(n)
    d={k:mean(v,k)for k in v[0]['modes']}
    assert len(v)==3
    replay_data.append(dict(case=n,B=1,S=x['q'][0],Hq=x['h'],Hkv=x['g'],left=x['w'][0],right=0,**{modes.get(k,k)+'_us':fmt(a)for k,a in d.items()},stripe_vs_ordered_pct=fmt(pct(d['ordered'],d['stripe'])),auto_vs_old_pct=fmt(pct(d['head'],d['optfull'])),auto_vs_upstream_pct=fmt(pct(d['upstream'],d['optfull'])),stripe_extra_MiB=fmt(peak(n,'stripe')-peak(n,'ordered')),auto_vs_old_MiB=fmt(peak(n,'optfull')-peak(n,'head')),**{modes.get(k,k)+'_MiB':fmt(peak(n,k))for k in d}))
write('replay.csv',replay_data)
sums=[]
for name,v in [('All 94',tables['combined']),('OperatorsForge', [r for r in tables['combined']if r['case']['name'].startswith('training')]),('Fixed',[r for r in tables['combined']if not r['case']['packed']]),('Packed',[r for r in tables['combined']if r['case']['packed']]),('Replay 12',tables['r3']),('Neighbors',tables['guard'])]:
    num=len(set(z['case']['name']for z in v))
    for k in v[0]['modes']:
        u=mean(v,k); delta=[peak(r['case']['name'],k)-peak(r['case']['name'],'finalbase')for r in v]
        sums.append(dict(suite=name,version=modes.get(k,k),cases=num,card_case_pairs=len(v),mean_us=fmt(u),sum_ms=fmt(u*num/1000),speedup_vs_base_pct=fmt(pct(mean(v,'finalbase'),u)),speedup_vs_old_pct=fmt(pct(mean(v,'head'),u)),repeat_pass=sum(all(z['modes'][k]['bits'])for z in v),identical_to_base=sum(all(z['modes'][k]['same_as_first'])for z in v),peak_step_MiB=fmt(max(peak(r['case']['name'],k)for r in v)),min_vs_base_MiB=fmt(min(delta)),max_vs_base_MiB=fmt(max(delta)),larger_than_base=sum(x>0 for x in delta)))
write('summary.csv',sums)
for d in sums:
    if d['suite'] in ('All 94','OperatorsForge','Replay 12','Neighbors'):print(*d.values())
for r in replay_data:print(r['case'],*(round(r[k],2)for k in ['ordered_us','stripe_us','cf4e06a_us','auto_vs_old_pct','auto_vs_upstream_pct','stripe_extra_MiB']))
for tag in ['r3','guard']:
    v=tables[tag]
    print(tag,'by card',[(i,round(pct(*(mean([r for r in v if int(r['card'])==i],k)for k in ['head','optfull'])),3)) for i in range(3)])
print('base vs up',max(peak(k,'finalbase')-peak(k,'upstream') for k in {x['case']['name']for x in tables['combined']}))
