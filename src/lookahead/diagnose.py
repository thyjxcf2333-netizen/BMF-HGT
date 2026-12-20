"""Post-hoc only: remove future arrivals from paired first-action replays."""
from dataclasses import replace
from multiprocessing import get_context
from statistics import mean
import torch
from src.action_value.common import (Action, Active, actor, finish, git, read, save,
                                     setup, signature, table)
from .run import OUT, keys, scenario, verify
from .policy import CFG
from .student import Student

DIAG=OUT/'diagnosis'


def replay(sc,prefix,x,a,net):
    env=Active(sc)
    for s in prefix:
        assert env.step(s[1:4])[1]==s[4]
    assert env.observe()==x
    result=finish(env,a,net)
    flows={j:v[0] for j,v in result['orders'].items()}
    verify(sc,prefix+result['steps'],flows)
    return sum(flows.values()),result


def without_arrivals(sc,t):
    rows=[(o,z) for o,z in zip(sc.orders,sc.scale,strict=True) if o.arrival<=t]
    return replace(sc,orders=tuple(o for o,z in rows),scale=tuple(z for o,z in rows))


@torch.inference_mode()
def case(key):
    scene,seed=key
    sc=scenario(key)
    net=actor()
    student=Student(net)
    env=Active(sc)
    logs=read(OUT/'main'/f'{scene}_{seed}.json')
    assert logs['student']['model']==student.hash
    assert {r['row']['signature'] for r in logs.values()}=={signature(sc)}
    assert logs['full']['steps']==logs['cache']['steps']
    log=logs['full']
    decisions,changes,raw=[],[],[]
    for i,(s,entry) in enumerate(zip(log['steps'],log['logs'],strict=True)):
        x=env.observe()
        b=Action(*s[1:4])
        a=Action(*entry['original'])
        if entry['options']:
            c,info=student(x)
            assert info['original']==a and a[:2]==b[:2]==c[:2]
            row=dict(scene=scene,seed=seed,step=i,time=x.time,options=len(entry['options']),
                     teacher=b.node,student=c.node,original=a.node,changed=int(a!=b),copied=int(c==b))
            decisions.append(row)
            if a!=b:
                n=len(sc.orders)
                truncated=without_arrivals(sc,x.time)
                prefix=log['steps'][:i]
                rec=dict(step=i)
                gains={}
                for label,world in [('all',sc),('stop',truncated)]:
                    if label=='stop' and len(world.orders)==n:
                        gains[label]=gains['all']
                        continue
                    cost1,base=replay(world,prefix,x,a,net)
                    cost2,plan=replay(world,prefix,x,b,net)
                    rec[label]=[base,plan]
                    gains[label]=(cost1-cost2)/n
                pred=(entry['values'][entry['options'].index(list(a))]-min(entry['values']))/n
                assert pred>0
                changes.append(dict(**row,future=n-len(truncated.orders),pred=pred,
                                    actual=gains['all'],stop=gains['stop'],
                                    arrival_effect=gains['all']-gains['stop']))
                raw.append(rec)
        assert env.step(b)[1]==s[4]
    save(DIAG/f'{scene}_{seed}.json',raw)
    return decisions,changes


def summarize(changes):
    rows=[]
    for scene in ['all',*CFG['scenes']]:
        for later in [True,False]:
            r=[d for d in changes if (d['future']>0)==later and scene in ('all',d['scene'])]
            if not r:
                continue
            rows.append(dict(scene=scene,later=later,n=len(r),
                **{k:mean(d[k] for d in r) for k in ['pred','stop','actual','arrival_effect']},
                win=sum(d['actual']>0 for d in r),loss=sum(d['actual']<0 for d in r),
                stop_win=sum(d['stop']>0 for d in r),
                erased=sum(d['stop']>0>=d['actual'] for d in r),
                rescued=sum(d['stop']<=0<d['actual'] for d in r),
                reversed=sum(d['stop']>0>d['actual'] for d in r)))
    return rows


if __name__=='__main__':
    setup()
    DIAG.mkdir(parents=True,exist_ok=False)
    with get_context('fork').Pool(CFG['workers']) as pool:
        parts=pool.map(case,keys('main'),chunksize=1)
    decisions=[d for p,_ in parts for d in p]
    changes=[d for _,p in parts for d in p]
    table(DIAG/'decisions.csv',decisions)
    table(DIAG/'switches.csv',changes)
    table(DIAG/'effects.csv',summarize(changes))
    save(DIAG/'metadata.json',dict(commit=git('rev-parse','HEAD'),choices=len(decisions),
        switches=len(changes),verified_branches=sum(2+2*(r['future']>0) for r in changes)))
    print(read(DIAG/'metadata.json'))
