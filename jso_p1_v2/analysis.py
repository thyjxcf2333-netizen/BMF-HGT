"""Pre-registered scenario-level paired comparisons. All held-out scenes retained."""
from statistics import mean
from itertools import combinations
import numpy as np
from .common import CFG,OUT,IDS,read,table


def group(rows,m):
    return [r for r in rows if r['method']==m]


def avg(rows,key):
    return mean(float(r[key]) for r in rows)


def total(rows,key):
    return sum(float(r[key]) for r in rows)


def paired(rows,methods,decision):
    costs={}
    for m in methods:
        g=group(rows,m)
        values=[]
        for case in IDS['test']:
            data=[r for r in g if int(r['case'])==case]
            assert len(data)==(1 if decision=='greedy' else len(CFG['test_random']))
            values.append(avg(data,'flow'))
        costs[m]=np.array(values)
    n=len(IDS['test'])
    rng=np.random.default_rng(CFG['bootstrap'])
    idx=rng.integers(n,size=(CFG['resamples'],n))
    contrasts=[]
    for a,b in combinations(methods,2):
        d=costs[a]-costs[b]
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        contrasts.append(dict(decision=decision,left=a,right=b,left_mean=costs[a].mean(),
             right_mean=costs[b].mean(),diff=d.mean(),low=lo,high=hi,
             wins=int(sum(d<0)),ties=int(sum(d==0)),losses=int(sum(d>0))))
    return contrasts


def main():
    results=read('test')
    sampled=[r for r in read('sampling') if r['decision']=='sample']
    gradients=read('gradients')
    summary,signal,costs,trajectory=[],[],[],[]
    for m in CFG['methods']+CFG['references']:
        rows=group(results,m)
        summary.append(dict(method=m,**{k:avg(rows,k) for k in ('flow','throughput','online_ms')},
                peak_mib=max(float(r['peak_mib']) for r in rows)))
        if m in CFG['references']:
            continue
        g=group(gradients,m)
        signal.append(dict(method=m,**{k:avg(g,k) for k in ('joint','actual','with_entropy','norm','ref_norm')},
                positive=sum(float(r['actual'])>0 for r in g),
                signal_n=int(total(g,'signal_n')),zero_signals=int(total(g,'zero_signals')),
                joint_agree=total(g,'joint_hits')/total(g,'signal_n'),
                actual_agree=total(g,'actual_hits')/total(g,'signal_n')))
        run=read(m+'_cost')
        costs.append(dict(method=m,**{k:int(total(run,k)) for k in ['main_steps','branches','extra_steps']},
            **{k:total(run,k) for k in ['wall_s','cpu_s','paired_s']},
            audit_s=total(g,'seconds'),audit_steps=int(total(g,'extra_steps'))))
        train=read(m+'_train')
        for k in range(1,17):
            data=[r for r in train if int(r['update'])==k]
            assert len(data)==8
            trajectory.append(dict(method=m,update=k,flow=avg(data,'flow'),reward=avg(data,'reward')))
    contrasts=paired(results,['B','A','C',*CFG['references']],'greedy')+paired(sampled,['B','A','C'],'sample')
    for name,data in [('summary',summary),('signal',signal),('cost',costs),('train_curve',trajectory),('contrasts',contrasts)]:
        table(OUT/(name+'.csv'),data)


if __name__=='__main__':
    main()
