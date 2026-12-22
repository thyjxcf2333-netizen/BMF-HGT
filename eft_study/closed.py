"""Serial, fresh P1 worker per episode. After setup only observations enter decisions."""
from random import Random
from time import perf_counter_ns
from multiprocessing import get_context
import csv
import platform
from src.phase44.common import memory
from .base import (ROOT,OUT,IDS,LOADS,CFG,Simulator,scene,K,N,EFT,options,features,trigger,
                   visible_work,bucket,plan,completed,meta,save,head,check,signature,sha)


def uniforms(case,rep):
    # Randomized Latin hypercube per decision index. Each repetition is marginally uniform.
    count=CFG['random_repeats']
    stream=Random(f"{CFG['random_seed']}/{case}")
    values=[]
    for _ in range(K):
        perm=list(range(count))
        stream.shuffle(perm)
        values.append((perm[rep]+stream.random())/count)
    return values


def decide(obs,m,rule,rates,u):
    a=EFT(obs)
    choice=a
    calls=steps=ns=0
    scores=''
    if m!='A':
        opts=options(obs,a)
        if len(opts)>1:
            if m=='D':
                hit=trigger(features(obs,a,opts),rule)
            elif m=='C':
                hit=u<rates[bucket(len(opts),visible_work(obs))]
            else:
                assert m=='B'
                hit=True
            if hit:
                calls=len(opts)
                stamp=perf_counter_ns()
                choice,steps,scores=plan(obs,a,opts)
                ns=perf_counter_ns()-stamp
    return a,choice,calls,steps,ns,scores


def episode(job):
    l,c,m,rep,rule,rates=job
    sc=scene(l,c)
    stream=uniforms(c,rep) if m=='C' else [0.]*K
    env=Simulator(sc)
    trace=[]
    key=dict(load=l,case=c,method=m,repeat=rep)
    for k in range(K):
        stamp=perf_counter_ns()
        obs=env.observe()
        a,b,calls,steps,search,scores=decide(obs,m,rule,rates,stream[k])
        elapsed=perf_counter_ns()-stamp
        # Reporting and audit outside the measured interval.
        opts=options(obs,a)
        size=len(opts)
        remain=visible_work(obs)
        available=size*remain if size>1 else 0
        assert a[:2]==b[:2] and b in opts and steps==calls*remain
        assert not calls or (size==calls and size>1)
        assert m!='B' or steps==available
        _,reward,_=env.step(b)
        trace.append(dict(**key,step=k,time=obs.time,order=a.order,task=a.task,eft=a.node,
                         node=b.node,size=size,remaining=remain,potential=available,branches=calls,
                         steps=steps,search_ns=search,ns=elapsed,reward=reward,scores=scores,
                         uniform=stream[k] if m=='C' else ''))
    peak=memory()
    flows=completed(env)
    def total(name):
        return sum(r[name] for r in trace)
    duration=env.time-min(o.arrival for o in sc.orders)
    row=dict(**key,signature=signature(sc),flow=env.mean_flow,throughput=N/duration,
             ms=total('ns')/K/1e6,peak_mib=peak,eligible=sum(r['size']>1 for r in trace),
             triggers=sum(r['branches']>0 for r in trace),changes=sum(r['node']!=r['eft'] for r in trace),
             branches=total('branches'),steps=total('steps'),potential=total('potential'),
             search_ms=total('search_ns')/K/1e6,flows=' '.join(map(str,flows)))
    return row,trace


def run():
    check()
    lock=meta('freeze')
    assert lock['config']==CFG
    for name,digest in lock['code'].items():
        assert sha(ROOT/name)==digest
    jobs=[(l,c,m,r,lock['rule'],lock['rates'][l]) for l in LOADS for c in IDS['test']
          for m in 'ABCD' for r in range(CFG['random_repeats'] if m=='C' else 1)]
    Random(CFG['run_order']).shuffle(jobs)
    save('evaluation',dict(commit=head(),system=platform.platform(),python=platform.python_version(),
             cpu=next(line.strip() for line in open('/proc/cpuinfo') if line.startswith('model name')),
             freeze=sha(OUT/'freeze.json'),jobs=len(jobs)))
    with (OUT/'episodes.csv').open('x') as f,(OUT/'trace.csv').open('x') as g:
        with get_context('fork').Pool(1,maxtasksperchild=1) as pool:
            for i,(row,trace) in enumerate(pool.imap(episode,jobs),1):
                if i==1:
                    a=csv.DictWriter(f,fieldnames=row,lineterminator='\n')
                    b=csv.DictWriter(g,fieldnames=trace[0],lineterminator='\n')
                    a.writeheader()
                    b.writeheader()
                a.writerow(row)
                b.writerows(trace)
                if i%144==0:
                    print(i,len(jobs),flush=True)


if __name__=='__main__':
    run()
