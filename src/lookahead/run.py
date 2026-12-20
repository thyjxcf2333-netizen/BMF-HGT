"""Run independent paired episodes and verify all executed decisions with P1."""
import os
import sys
import platform
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter
from multiprocessing import get_context
import torch
from src.concurrency.dispatch import Dispatch
from src.concurrency.scenario import generate
from src.phase44.evaluate import Decide
from src.action_value.common import (Active, Simulator, audit, actor, choose, WEIGHT, ROOT,
                                     read, save, table, signature, git, digest, setup)
from .policy import CFG,Planner

OUT=Path(os.environ.get('LOOKAHEAD_OUT',ROOT/'reports/lookahead'))


def keys(stage):
    return [(scene,s) for scene,(lo,hi) in CFG[stage].items() for s in range(lo,hi+1)]


def scenario(key):
    scene,seed=key
    return generate(seed=seed,**CFG['scenes'][scene])


def verify(sc,steps,flows):
    env=Simulator(sc)
    assert len(steps)==4*len(sc.orders)
    for t,j,i,n,r in steps:
        assert env.time==t and env.step((j,i,n))[1]==r
    audit(env)
    assert env.flow_times=={int(j):v for j,v in flows.items()}
    assert -sum(s[4] for s in steps)==sum(env.flow_times.values())
    return env.mean_flow


def controller(name,net):
    if name=="immediate":
        from .policy import Immediate
        return Immediate(net)
    if name in ('fcfs','heft'):
        return Dispatch(name)
    if name=='bmf2':
        return Decide(name)
    if name=='student':
        from .student import Student
        return Student(net)
    return Planner(name,net) if name!='original' else None


def episode(key,sc,name,net):
    env=Active(sc)
    agent=controller(name,net)
    steps,logs=[],[]
    while not env.done:
        start=perf_counter()
        x=env.observe()
        if name=='original':
            a=choose(net,x)
            info={}
        elif name in CFG['baselines']:
            a=agent(x)
            info={}
        else:
            a,info=agent(x)
        dt=perf_counter()-start
        if info:
            assert a[:2]==info['original'][:2]
        if name=='bmf2':
            info['simulations']=2 if len(list(x.actions()))>1 else 0
        _,reward,_=env.step(a)
        steps.append([x.time,*a,reward])
        logs.append(dict(seconds=dt,active=len(x.orders),**info))
    env.check()
    assert verify(sc,steps,env.flow_times)==env.mean_flow
    row=dict(scene=key[0],seed=key[1],method=name,flow=env.mean_flow,
             ms=1000*mean(z['seconds'] for z in logs),decisions=len(logs),
             simulations=sum(z.get('simulations',0) for z in logs),
             simulated_steps=sum(z.get('steps',0) for z in logs) if name!='bmf2' else '',
             reused=sum(z.get('reused',0) for z in logs),
             changed=sum(tuple(z['original'])!=tuple(s[1:4]) for z,s in zip(logs,steps) if 'original' in z),
             search_ms=1000*mean(z.get('search_s',0) for z in logs) if name!='bmf2' else '',
             signature=signature(sc))
    return dict(row=row,steps=steps,logs=logs,flows=env.flow_times,model=getattr(agent,'hash',None))


@torch.inference_mode()
def run(job):
    stage,key=job
    net=actor()
    sc=scenario(key)
    methods=CFG['baselines']+list(CFG['plans'])
    if stage=='main':
        methods.append('student')
    Random(f'lookahead/sequence/{key}').shuffle(methods)
    # Warm up once per instance, before the randomized evaluations.
    choose(net,Active(sc).observe())
    results={}
    for m in methods:
        log=episode(key,sc,m,net)
        results[m]=log
    assert results['cache']['steps']==results['full']['steps']
    save(OUT/stage/f'{key[0]}_{key[1]}.json',results)
    return [r['row'] for r in results.values()]


def groups(rows):
    result=[]
    for scene in sorted({r['scene'] for r in rows}|{'all'}):
        for m in sorted({r['method'] for r in rows}):
            block=[r for r in rows if r['method']==m and scene in ('all',r['scene'])]
            result.append(dict(scene=scene,method=m,n=len(block),**{
                k:mean(r[k] for r in block) if block[0][k]!='' else ''
                for k in ('flow','ms','simulations','simulated_steps','reused','changed','search_ms')}))
    return result


if __name__=='__main__':
    setup()
    stage=sys.argv[1]
    assert stage in ('pilot','main')
    if stage=='main':
        assert read(OUT/'pilot/gate.json')['passed']
    out=OUT/stage
    out.mkdir(exist_ok=False,parents=True)
    jobs=sorted(keys(stage),key=lambda k:-CFG['scenes'][k[0]]['n'])
    save(out/'metadata.json',dict(config=CFG,actor=digest(WEIGHT),commit=git('rev-parse','HEAD'),
        python=platform.python_version(),torch=str(torch.__version__),platform=platform.platform(),
        cpu=next(s for s in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in s)))
    rows=[]
    t=perf_counter()
    with get_context('fork').Pool(CFG['workers']) as pool:
        for i,part in enumerate(pool.imap_unordered(run,[(stage,k) for k in jobs])):
            rows.extend(part)
            print(i+1,len(jobs),part[0]['scene'],part[0]['seed'],round(perf_counter()-t,1),flush=True)
    rows.sort(key=lambda r:(r['scene'],r['seed'],r['method']))
    table(out/'cases.csv',rows)
    summary=groups(rows)
    table(out/'summary.csv',summary)
    if stage=='pilot':
        scores={r['method']:r['flow'] for r in summary if r['scene']=='all'}
        save(out/'gate.json',dict(passed=any(scores[m]<scores['original'] for m in CFG['plans']),
                                 scores=scores))
