"""Aggregate the locked comparison at the DAG level; never pool seed replicas as new graphs."""
from collections import defaultdict
from statistics import mean
import json
import numpy as np
from jso.common import table
from .data import CFG,OUT,read


def stats(rows):
    return dict(**{k:mean(float(r[k]) for r in rows) for k in
                   ('cost','ms','energy_j','t_ratio','e_ratio','gap','all_remote')},
                remote_rate=sum(int(r['offload']) for r in rows)/sum(int(r['free']) for r in rows))


def diff(x,y):
    d=x-y
    return dict(delta=d.mean(),wins=int((d < -1e-10).sum()),ties=int((abs(d)<=1e-10).sum()),
                losses=int((d>1e-10).sum()))


def run():
    complete=json.loads((OUT/'test/complete.json').read_text())
    seeds,sizes=complete['seeds'],complete['sizes']
    split={r['h']:r['split'] for r in read('manifest.csv')}
    assert len(split)==7000
    curves=[]
    dynamics=[]
    for seed in seeds:
        train=read(f'seed{seed}/train.csv')
        assert len(set(r['h'] for r in train))==len(train) and all(split[r['h']]=='train' for r in train)
        updates=read(f'seed{seed}/updates.csv')
        for k in sorted({int(r['update']) for r in train}):
            log=[r for r in updates if int(r['update'])==k]
            dynamics.append(dict(seed=seed,update=k,**stats([r for r in train if int(r['update'])==k]),
                     **{key:mean(float(r[key]) for r in log) for key in
                        ('entropy','kl','grad_norm','value_loss','penalty')}))
        for phase in ['validation','expanded']:
            if not (OUT/f'seed{seed}/{phase}.csv').exists():
                continue
            val=read(f'seed{seed}/{phase}.csv')
            assert all(split[r['h']]=='validation' for r in val)
            for k in sorted({int(r['update']) for r in val}):
                for mode in ['sample','greedy']:
                    group=[r for r in val if int(r['update'])==k and (r['draw']=='0')==(mode=='greedy')]
                    curves.append(dict(seed=seed,phase=phase,update=k,mode=mode,**stats(group)))
    table(OUT/'validation_summary.csv',curves)
    table(OUT/'train_summary.csv',dynamics)
    rows=[r for n in sizes for r in read(f'test/n{n}.csv')]
    assert all(split[r['h']]=='test' for r in rows)
    assert len(set((r['seed'],r['h'],r['method']) for r in rows))==len(rows)
    data=defaultdict(dict)
    summary=[]
    seed_stats=[]
    for r in rows:
        data[r['h']][int(r['seed']),r['method']]=r
    assert len(data)==100*len(sizes)
    heads=['JJ','HJ','JH','RJ','JR']
    methods=['Local','Remote','HEFT']+heads
    bysize={}
    for n in sizes+[0]:
        subset=[r for r in rows if n==0 or int(r['n'])==n]
        for m in methods:
            group=[r for r in subset if r['method']==m]
            summary.append(dict(n=n,method=m,**stats(group)))
            if m=='JJ':
                for s in seeds:
                    part=[r for r in group if int(r['seed'])==s]
                    comp=np.array([float(data[r['h']][0,'HEFT']['cost']) for r in part])
                    seed_stats.append(dict(n=n,seed=s,**stats(part),
                                      **diff(np.array([float(r['cost']) for r in part]),comp)))
    table(OUT/'summary.csv',summary)
    table(OUT/'seed_stats.csv',seed_stats)
    paired=[]
    identities=[]
    for h,g in data.items():
        def get(s,m):
            return g[s if m in heads else 0,m]
        avg={m:mean(float(get(s,m)['cost']) for s in seeds) for m in methods}
        d1=avg['JH']-avg['HEFT']
        d2=avg['JJ']-avg['HJ']
        task=.5*(d1+d2)
        node=.5*(avg['HJ']-avg['HEFT']+avg['JJ']-avg['JH'])
        assert abs(task+node-avg['JJ']+avg['HEFT'])<1e-10
        n=int(get(0,'HEFT')['n'])
        paired.append(dict(n=n,h=h,**avg,task=task,node=node,interaction=d2-d1))
        for s in seeds:
            def equal(m,b):
                return int(get(s,m)['actions']==get(s,b)['actions'])
            identities.append(dict(n=n,h=h,seed=s,JJ_JR=equal('JJ','JR'),RJ_Remote=equal('RJ','Remote'),
                            JJ_Remote=equal('JJ','Remote'),JJ_HJ=equal('JJ','HJ'),
                            free=get(s,'JJ')['free'],offload=get(s,'JJ')['offload'],
                            remote_prob=get(s,'JJ')['remote_prob']))
    table(OUT/'paired.csv',paired)
    table(OUT/'identities.csv',identities)
    rng=np.random.default_rng(CFG['bootstrap_seed'])
    contrasts=[]
    for n in sizes+[0]:
        chunk=[x for x in paired if n==0 or x['n']==n]
        # Equal number of independent graphs per size. One resampling matrix for all contrasts.
        width=CFG['test_per_size']
        strata=len(chunk)//width
        idx=rng.integers(0,width,size=(CFG['bootstrap_draws'],strata,width))
        idx+=np.arange(strata)[None,:,None]*width
        for a,b in [('JJ','HEFT'),('JJ','Remote'),('JJ','JH'),('JJ','HJ'),('JJ','JR'),
                    ('JJ','RJ'),('JH','HEFT'),('HJ','HEFT'),('task','zero'),('node','zero'),
                    ('interaction','zero')]:
            x=np.array([r[a] for r in chunk])
            y=np.array([r.get(b,0.) for r in chunk])
            lo,hi=np.quantile((x-y)[idx].mean(axis=(1,2)),[.025,.975])
            contrasts.append(dict(n=n,left=a,right=b,**diff(x,y),low=lo,high=hi))
    table(OUT/'contrasts.csv',contrasts)
    print('All sizes: cost, ms, J, eligible remote, latency ratio, energy ratio')
    for r in summary:
        if not r['n']:
            print(r['method'],*(round(r[k],6) for k in ('cost','ms','energy_j','remote_rate','t_ratio','e_ratio')))
    print('identical JJ-JR, RJ-R, JJ-R, JJ-HJ',*(sum(r[k] for r in identities) for k in
          ('JJ_JR','RJ_Remote','JJ_Remote','JJ_HJ')))
    print('decisions eligible/remote',*(sum(int(r[k]) for r in identities) for k in ('free','offload')))
    print('estimated remote probability',mean(float(r['remote_prob']) for r in identities))


if __name__=='__main__':
    run()
