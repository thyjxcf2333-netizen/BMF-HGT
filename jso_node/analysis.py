"""Paired case estimates, one-decision opportunity, and historical credit checks."""
import csv
import json
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get('NODE_OUT',ROOT/'records'))
CFG = json.loads((ROOT/'config.json').read_text())
LOADS = list(CFG['loads'])
START = CFG['case_start']+CFG['calibration']
CASES = list(range(START,CFG['case_start']+CFG['cases']))


def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def groups(rows,*keys):
    out=defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def avg(rows,key):
    return mean(float(r[key]) for r in rows)


def contrast(arr):
    x=np.asarray(arr)
    rng=np.random.default_rng(CFG['bootstrap_seed'])
    sample=rng.integers(len(x),size=(CFG['bootstrap_repeats'],len(x)))
    lo,hi=np.quantile(x[sample].mean(1),[.025,.975])
    return dict(diff=x.mean(),lo=lo,hi=hi,wins=int(sum(x<0)),ties=int(sum(x==0)),losses=int(sum(x>0)))


def episodes():
    data=read('episodes')
    assert len(data)==CFG['cases']*3*8
    summary=[]
    for load in LOADS:
        runs=groups([r for r in data if r['load']==load],'rule')
        fixed=sorted(m for m, in runs if m.isdigit())
        assert len(fixed)==6
        cal={m:avg([r for r in rows if int(r['case'])<START],'flow') for (m,),rows in runs.items()}
        chosen=min(fixed,key=cal.get)
        jobs={m:[r for r in rows if int(r['case'])>=START] for (m,),rows in runs.items()}
        assert all([int(r['case']) for r in rows]==CASES for rows in jobs.values())
        costs={m:np.array([float(r['flow']) for r in rows]) for m,rows in jobs.items()}
        for m,rows in jobs.items():
            summary.append(dict(load=load,rule=m,calibration=cal[m],selected=chosen,mean=costs[m].mean(),
                                active=avg(rows,'active_time'),peak=avg(rows,'peak'),
                                same_path=sum(x['actions']==y['actions'] for x,y in zip(rows,jobs['C'])),
                                **contrast(costs[m]-costs[chosen]),
                                **{'vs_c_'+k:v for k,v in contrast(costs[m]-costs['C']).items()}))
    write('summary',summary)


def opportunity():
    states=read('states')
    branches=groups(read('branches'),'load','case','step','suffix')
    allrows=[]
    assert len(states)==CFG['cases']*3*64
    for s in states:
        if len(s['mask'])==1:
            continue
        for suffix in ('C','eft'):
            rows=branches.pop((s['load'],s['case'],s['step'],suffix))
            assert ''.join(r['role'] for r in rows)==s['mask']
            cost={r['role']:float(r['flow']) for r in rows}
            own={r['role']:int(r['own']) for r in rows}
            for r in rows:
                f=list(map(int,r['flows'].split()))
                assert len(f)==16 and f[int(s['order'])]==int(r['own'])
                assert sum(f)==int(r['own'])+int(r['others'])==16*float(r['flow'])
            lo=min(cost.values())
            best=''.join(m for m in cost if cost[m]==lo)
            c=s['chosen']
            assert abs(sum(float(s['p'+m]) for m in cost)-1)<1e-5
            # Credit own/other changes only for the deterministic EFT comparison.
            own_gain=own[c]-own[s['eft']]
            gain=cost[c]-cost[s['eft']]
            allrows.append(dict(**s,suffix=suffix,best=best,spread=max(cost.values())-lo,
                  loss=cost[c]-lo,miss=int(cost[c]>lo),eft_loss=cost[s['eft']]-lo,
                  eft_gain=gain,own_gain=own_gain,others_gain=16*gain-own_gain,
                  local_unique=int(best=='0'),edge_unique=int(best in ('1','2')),
                  pending_group=int(int(s['pending'])>0),large=int(int(s['work'])>18),
                  local_speed=2 if int(s['order'])%2==0 else 4,
                  **{'flow'+str(m):cost.get(str(m),'') for m in range(3)}))
    assert not branches
    write('interventions',allrows)
    rows=[r for r in allrows if int(r['case'])>=START]
    stats=[]
    for keys in [(),('mask',),('mask','pending_group'),('mask','large','local_speed')]:
        for (load,suffix,*labels),g in groups(rows,'load','suffix',*keys).items():
            more=dict(zip(keys,labels))
            stats.append(dict(load=load,suffix=suffix,**{k:more.get(k,'all') for k in
                    ('mask','pending_group','large','local_speed')},n=len(g),different=sum(r['spread']>0 for r in g),
                    ties=sum(len(r['best'])>1 for r in g),**{k:avg(g,k) for k in
                    ('spread','loss','miss','eft_loss','eft_gain','own_gain','others_gain','local_unique','edge_unique')}))
    write('strata',stats)
    matches=[]
    for (case,order,task,mask,suffix),g in groups(rows,'case','order','task','mask','suffix').items():
        for a,b in combinations(g,2):
            assert a['load']!=b['load'] and a['work']==b['work']
            matches.append(dict(case=case,order=order,task=task,work=a['work'],mask=mask,suffix=suffix,
                  load_a=a['load'],load_b=b['load'],best_a=a['best'],best_b=b['best'],
                  disjoint=int(not set(a['best']).intersection(b['best'])),
                  pending_a=a['pending'],pending_b=b['pending'],busy_a=a['busy'],busy_b=b['busy']))
    write('matched',matches)
    write('flips',[dict(load_a=a,load_b=b,suffix=s,n=len(g),flips=sum(r['disjoint'] for r in g),
                        rate=avg(g,'disjoint')) for (a,b,s),g in groups(matches,'load_a','load_b','suffix').items()])


def agreement(x,y):
    return int(x*y>0) if abs(x)>1e-8 and abs(y)>1e-8 else None


def replay():
    logged=read('historical')
    samples=groups(read('sampled'),'case','step')
    summary=[]
    pairs=[]
    for r in logged:
        if int(r['choices'])<2:
            continue
        g=samples.pop((r['case'],r['step']))
        by_role=groups(g,'role')
        assert len(g)==CFG['streams']*len(by_role)==CFG['streams']*int(r['choices'])
        roles=[m for m, in by_role]
        def vector(k):
            return np.array([avg(by_role[m,],k) for m in roles])
        p=vector('prob')
        p=p/p.sum()
        v=vector('mc')
        ga=vector('advantage')
        assert np.ptp(v+vector('flow'))<1e-7
        idx=roles.index(r['role'])
        advantage=v[idx]-v@p
        historical=float(r['advantage'])
        post=vector('p_final')
        pre=vector('p_init')
        summary.append(dict(case=r['case'],step=r['step'],checkpoint=r['checkpoint'],
                    sample_adv=historical,node_centered=advantage,gae_centered=ga[idx]-ga@p,
                    direction=agreement(advantage,historical),improve=(post/post.sum()-pre/pre.sum())@v,
                    room=max(v)-v@p,abs_adv=abs(historical),abs_node=abs(advantage),
                    baseline_error=abs(float(r['mc'])-float(r['value']))))
        for a,b in combinations(roles,2):
            x,y=by_role[a,],by_role[b,]
            assert [z['stream'] for z in x]==[z['stream'] for z in y]==list(map(str,range(4)))
            def delta(key):
                return np.array([float(i[key])-float(j[key]) for i,j in zip(x,y)])
            mc=delta('mc')
            gae=delta('advantage')
            d=mc.mean()
            pairs.append(dict(case=r['case'],step=r['step'],checkpoint=r['checkpoint'],a=a,b=b,
                     mc=d,gae=gae.mean(),immediate=delta('immediate').mean(),abs_mc=abs(d),
                     sign=agreement(d,gae.mean()),halves=agreement(mc[:2].mean(),mc[2:].mean()),
                     same_immediate=int(abs(delta('immediate').mean())<1e-8),
                     zero_final=int(abs(d)<1e-8)))
    assert not samples
    write('credit',summary)
    write('credit_pairs',pairs)
    stats=[]
    for k in ['all',*map(str,CFG['training_snapshots'])]:
        h=[r for r in summary if k=='all' or r['checkpoint']==k]
        g=[r for r in pairs if k=='all' or r['checkpoint']==k]
        out=dict(checkpoint=k,n=len(h),pairs=len(g),**{key:avg(h,key) for key in
                 ('abs_adv','abs_node','baseline_error','improve','room')},
                 **{key:avg(g,key) for key in ('abs_mc','same_immediate','zero_final')})
        for rows,key in [(h,'direction'),(g,'sign'),(g,'halves')]:
            active=[r for r in rows if r[key] is not None]
            out[key+'_n']=len(active)
            out[key]=avg(active,key)
        out['corr']=round(float(np.corrcoef([r['sample_adv'] for r in h],[r['node_centered'] for r in h])[0,1]),12)
        stats.append(out)
    write('signal',stats)


if __name__=='__main__':
    episodes()
    opportunity()
    replay()
