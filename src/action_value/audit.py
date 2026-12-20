"""Full-history verification and post-hoc analyses. No simulator changes."""
import csv
from multiprocessing import get_context
from collections import defaultdict
import numpy as np
from .common import *
from .closed import RULES, CLOSED, aggregate
from .evaluate import EVAL, METHODS, metrics
from .learn import MODELS


def check_pair(path):
    data=read(path)
    case=data['case']
    sc=scene(case)
    assert data['signature']==signature(sc) and case in cases(data['group'])
    steps,base=data['steps'],data['orders']
    verify(sc,steps,base)
    env=Simulator(sc)
    branches={r['step']:r for r in data['branches']}
    labels={}
    for t,s in enumerate(steps):
        a=Action(*s[1:4])
        opts=alternatives(env.observe(),a)
        assert bool(opts)==(t in branches)
        if opts:
            r=branches[t]
            assert list(map(list,opts))==r['options']
            outcomes=[]
            for b,act in zip(r['forks'],opts,strict=True):
                if b is None:
                    assert act==a
                    outcomes.append(base)
                else:
                    assert b['steps'][0][1:4]==list(act) and act!=a
                    verify(sc,steps[:t]+b['steps'],b['orders'])
                    outcomes.append(b['orders'])
            for k,arm in enumerate(opts[1:]):
                y=targets(outcomes[0],outcomes[k+1],str(a.order))
                assert y==r['targets'][k] and abs(N*y[1]-y[2]-y[3])<1e-8
                labels[case,t,arm.node]=y
        env.step(a)
    return labels


def check_closed(path):
    d=read(path)
    sc=scene(d['case'])
    assert signature(sc)==d['signature'] and d['case'] in cases('closed')
    verify(sc,d['steps'],d['orders'])
    for r in d['decisions']:
        executed=d['steps'][r['step']][1:4]
        assert r['original'][:2]==executed[:2] and executed in r['options']
        if r['scores'] is not None:
            k=min(range(len(r['options'])),key=lambda i:(r['scores'][i],r['options'][i]!=r['original'],r['options'][i][2]))
            assert executed==r['options'][k]
    assert mean(v[0] for v in d['orders'].values())==d['flow']
    return dict(case=d['case'],mode=d['mode'],flow=d['flow'],choices=len(d['decisions']),
                changed=sum(r['changed'] for r in d['decisions']))


def parse(raw):
    meta=['case','step','order','task','local_node','edge','original','pending','active']
    result={k:int(raw[k]) for k in meta}
    for method in ['truth']+METHODS:
        result[method]=[float(raw[f'{method}_{k}']) for k in CFG['targets']]
    return result


def check_csv(path,calculated):
    with path.open() as f:
        for old,new in zip(csv.DictReader(f),calculated,strict=True):
            assert all(old[k]==str(v) or abs(float(old[k])-float(v))<1e-9 for k,v in new.items()),new


def alignment(rows):
    # For interpretation only. True outcomes are never used for closed-loop rankings.
    groups=defaultdict(list)
    for r in rows:
        groups[r['case'],r['step']].append(r)
    regrets=[]
    for key,group in groups.items():
        first=group[0]
        choices=[first['local_node']]+[r['edge'] for r in group]
        original=choices.index(first['original'])
        truth=[0]+[r['truth'][1] for r in group]
        for m in ['original','nominal','local','competition','graph','own','additive','visible']:
            if m=='original':
                idx=original
            else:
                def estimate(r):
                    if m=='own':
                        return r['graph'][3]/N
                    if m=='additive':
                        return (r['graph'][3]+r['graph'][2])/N
                    return r[m][1]
                score=[0]+[estimate(r) for r in group]
                idx=min(range(len(score)),key=lambda i:(score[i],i!=original,choices[i]))
            regrets.append(dict(case=key[0],step=key[1],method=m,selected=choices[idx],
                                regret=truth[idx]-min(truth),vs_original=truth[idx]-truth[original]))
    table(OUT/'ranking.csv',regrets)
    table(OUT/'ranking_summary.csv',[dict(method=m,states=len(d),best=sum(r['regret']==0 for r in d),
        regret=mean(r['regret'] for r in d),vs_original=mean(r['vs_original'] for r in d))
        for m in RULES for d in [[r for r in regrets if r['method']==m]]])
    y=np.array([r['truth'] for r in rows])
    f=y[:,1]
    table(OUT/'alignment.csv',[dict(target=name,negative=int(sum(a<0)),positive=int(sum(a>0)),
          conflict=int(sum(f*a<0)),concordant=int(sum(f*a>0)),improved_but_flow_worse=int(sum((a<0)&(f>0))),
          correlation=float(np.corrcoef(a,f)[0,1]))
          for name,a in zip(CFG['targets']+['nominal'],[*y.T,np.array([r['nominal'][1] for r in rows])])])
    # This flag can only be known retrospectively.
    last={s:max(o.arrival for o in scene(s).orders) for s in cases('holdout')}
    stamps={s:read(OUT/'pairs'/f'{s}.json')['steps'] for s in cases('holdout')}
    table(OUT/'arrival_diagnostic.csv',[dict(future=int(flag),**m) for flag in [False,True]
          for d in [[r for r in rows if (stamps[r['case']][r['step']][0]<last[r['case']])==flag]]
          for m in metrics(d) if m['target'] in ('wait','flow')])


if __name__=='__main__':
    setup()
    manifest=read(MODELS/'metadata.json')
    assert manifest['config']==CFG and manifest['actor']==digest(WEIGHT)
    assert manifest['train_cases']==list(cases('train'))
    assert all(digest(MODELS/f'{m}.pt')==manifest['weights'][m] for m in CFG['variants'])
    with get_context('fork').Pool(8) as pool:
        labels={key:y for group in pool.map(check_pair,[OUT/'pairs'/f'{s}.json'
                     for part in ['train','holdout'] for s in cases(part)]) for key,y in group.items()}
        runs=pool.map(check_closed,[CLOSED/f'{s}_{m}.json' for s in cases('closed') for m in RULES])
    with (EVAL/'predictions.csv').open() as f:
        held=list(map(parse,csv.DictReader(f)))
    assert len(held)==len(labels)-manifest['count']
    for r in held:
        assert r['case'] in cases('holdout') and labels.pop((r['case'],r['step'],r['edge']))==r['truth']
    assert all(s in cases('train') for s,t,n in labels)
    check_csv(CLOSED/'cases.csv',runs)
    check_csv(CLOSED/'summary.csv',aggregate(runs))
    check_csv(EVAL/'metrics.csv',metrics(held))
    alignment(held)
    episodes=len(runs)+len(labels)+len(held)+len(cases('train'))+len(cases('holdout'))
    result=dict(train_pairs=len(labels),held_pairs=len(held),closed=len(runs),verified=episodes,
                actions=4*N*episodes)
    save(OUT/'audit.json',result)
    print(result)
