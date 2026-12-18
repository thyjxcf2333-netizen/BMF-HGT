"""Summarize all matched episodes. Load and queue diagnostics remain separate."""
import csv
from dataclasses import replace
from statistics import mean

from src.phase44.common import table
from .check import REPORT, CONFIG, generate


def read(name):
    with (REPORT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def compare_inputs(c, seed):
    n, initial, interval, pause = CONFIG['cases'][c]
    a,b = (generate(n,seed,e,initial,interval,pause) for e in (2,4))
    assert a.scale==b.scale and a.plant==replace(b.plant,edge=b.plant.edge[:2])
    for x,y in zip(a.orders,b.orders):
        assert x==replace(y,tasks=tuple(replace(t,edges=t.edges[:1]) if t.edges else t for t in y.tasks))


def summarize():
    results, pairs, loads, split = [], [], [], []
    for group,edges in [('fixed',2),('expanded',4)]:
        rows=[x for tail in ('','_extra','_replication') for x in read(group+tail)]
        audit=[x for tail in ('','_replication') for x in read(group+tail+'_audit')]
        assert len(rows)==len(audit)==175
        for case in CONFIG['cases']:
            seeds = CONFIG['seeds'] + (CONFIG['extra']+CONFIG['replication'] if case=='high' else [])
            sample = [x for x in rows if x['case']==case]
            for seed in seeds:
                compare_inputs(case,seed)
                batch = [r for r in sample if int(r['seed'])==seed]
                assert sorted(x['method'] for x in batch)==sorted(CONFIG['methods'])
                assert len({x['signature'] for x in batch})==1
                assert all(int(x['edges'])==edges for x in batch)
            assert len(sample)==5*len(seeds)
            def values(m):
                by_seed={int(x['seed']):float(x['flow']) for x in sample if x['method']==m}
                return [by_seed[s] for s in seeds]
            for m in ('fcfs','heft','ppo','bmf2','top2'):
                data=[x for x in sample if x['method']==m]
                diag=[x for x in audit if x['case']==case and x['method']==m]
                assert len(diag)==len(data)
                def avg(k,rows=data):
                    return mean(float(x[k]) for x in rows)
                meta=dict(group=group,case=case,method=m,count=len(seeds))
                results.append(dict(**meta,**{k:avg(k) for k in ('flow','throughput','ms','mib')}))
                peaks=[int(x['peak']) for x in data]
                loads.append(dict(**meta,min_peak=min(peaks),max_peak=max(peaks),
                                  in_band=avg('in_band'),time_mean=avg('time_mean'),
                                  decision_mean=avg('decision_mean'),agv_busy=avg('agv_busy',diag),
                                  agv_wait=avg('agv_wait',diag),
                                  contested=avg('simultaneous_legal_orders_share_high',diag) if case=='high' else ''))
                if m=='bmf2':
                    continue
                a,b=values('bmf2'),values(m)
                for segment,lo,hi in [('all',0,len(seeds))]+([('first10',0,10),('next10',10,20)] if case=='high' else []):
                    x,y=a[lo:hi],b[lo:hi]
                    delta=[p-q for p,q in zip(x,y)]
                    split.append(dict(group=group,case=case,reference=m,segment=segment,bmf=mean(x),
                                      baseline=mean(y),reduction_pct=100*(1-mean(x)/mean(y)),
                                      wins=sum(d<0 for d in delta),ties=delta.count(0),losses=sum(d>0 for d in delta)))
                for s,p,q in zip(seeds,a,b):
                    pairs.append(dict(group=group,case=case,seed=s,reference=m,bmf=p,baseline=q,difference=p-q))
    for name,rows in [('metrics',results),('paired_flow',pairs),('flow_comparison',split),('diagnostics',loads)]:
        table(REPORT/(name+'.csv'),rows)


if __name__=='__main__':
    summarize()
