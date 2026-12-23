"""Only A drives the real trajectory. D and truth are offline evaluation procedures."""
import sys
import platform
from random import Random
from time import perf_counter_ns
from multiprocessing import get_context
from copy import deepcopy
from eft_study.base import options,visible_work,features
from .common import (ROOT,OUT,CFG,IDS,K,N,EFT,Simulator,check,head,read,table,save,meta,
                     sha,bank,scene,completed,signature)
from .predict import visible,historical,run

METHODS=['B','C','D','Bstep']


def oracle(obs,opts,token,sc):
    extra=tuple(o for o in sc.orders if o.arrival>obs.time)
    return run(obs,opts,token,CFG['worlds'],lambda draw:(extra,-2,0))


def actual(env,action):
    sim=deepcopy(env)
    sim.step(action)
    while not sim.done:
        sim.step(EFT(sim.observe()))
    return completed(sim)


def methods(obs,opts,sc,token,history,carry):
    v=visible_work(obs)
    full=v+4*(N-len(obs.orders))
    worlds=CFG['worlds']
    budget=worlds*full*len(opts)
    if full>v:
        count,carry=divmod(budget+carry,v*len(opts))
    else:
        count=worlds
    names=['B','C','Bstep']
    Random(f"{CFG['order_rng']}/{token}").shuffle(names)
    results={}
    for name in names+['D']:
        start=perf_counter_ns()
        if name=='C':
            values,ledger=historical(obs,opts,token,history)
        elif name=='D':
            values,ledger=oracle(obs,opts,token,sc)
        else:
            values,ledger=visible(obs,opts,token,count if name=='Bstep' else worlds)
        totals=[sum(row) for row in zip(*values)]
        dt=perf_counter_ns()-start
        results[name]=(totals,values,ledger,dt)
    assert results['B'][1]==results['Bstep'][1][:worlds]
    if v==full:
        assert all(results[m][1]==results['B'][1] for m in METHODS)
    return results,carry


def initialize(data,averages):
    global HIST,MEANS
    HIST,MEANS=data,averages


def case(row):
    load,c=row['load'],int(row['case'])
    sc=scene(load,c)
    assert signature(sc)==row['signature']
    env=Simulator(sc)
    candidates,effort,path=[],[],[]
    carry=0
    for k in range(K):
        stamp=perf_counter_ns()
        obs=env.observe()
        a=EFT(obs)
        a_ns=perf_counter_ns()-stamp
        stamp=perf_counter_ns()
        opts=options(obs,a)
        setup_ns=perf_counter_ns()-stamp
        key=dict(load=load,case=c,step=k)
        if len(opts)>1:
            token=f"{row['nonce']}/{k}"
            pred,carry=methods(obs,opts,sc,token,HIST[load],carry)
            assert env.observe()==obs
            flows=[actual(env,x) for x in opts]
            true=[sum(f)/N for f in flows]
            j=opts.index(a)
            desc=features(obs,a,opts)
            base=desc['estimate']
            n=len(obs.orders)
            for i,b in enumerate(opts):
                order=next(o for o in obs.orders if o.id==a.order)
                task=order.tasks[a.task]
                u,w,d=obs.plant.timing(task,b.node)
                clock=obs.time
                queue=[]
                for r in obs.tasks:
                    if r.kind=='C' and r.resource==b.node and r.assigned is not None and r.start is None:
                        o=next(o for o in obs.orders if o.id==r.order)
                        up,work,_=obs.plant.timing(o.tasks[r.task],b.node)
                        queue.append((r.assigned+up,r.order,r.task,work))
                for t,oid,tid,length in sorted(queue):
                    if (t,oid,tid)<(obs.time+u,b.order,b.task):
                        clock=max(clock,t)+length
                delay=max(clock-obs.time,u)+w+d
                assert delay>=base and (i!=j or delay==base)
                data=dict(**key,time=obs.time,arrived=n,order=a.order,task=a.task,work=task.work,
                          active=desc['active'],rivals=desc['rivals'],eft=a.node,node=b.node,
                          actual_flow=true[i],actual_gain=true[j]-true[i],A_delay=delay,
                          A_gain=(base-delay)/N,flows=' '.join(map(str,flows[i])))
                for m in METHODS:
                    totals,values,ledger,_=pred[m]
                    raw=totals[i]/len(values)
                    visible_only=m in ('B','Bstep')
                    offset=(N-n)*MEANS[load] if visible_only else 0
                    data[m+'_flow']=(raw+offset)/N
                    data[m+'_gain']=(totals[j]-totals[i])/len(values)/N
                    data[m+'_totals']=' '.join(str(item[i]) for item in values)
                    if visible_only:
                        data[m+'_visible']=raw/n
                candidates.append(data)
            cost=dict(**key,token=token,arrived=n,size=len(opts),visible=visible_work(obs),
                      a_ns=a_ns,options_ns=setup_ns,carry=carry,
                      donors=' '.join(str(x[0]) for x in pred['C'][2]),
                      distance=' '.join(str(x[1]) for x in pred['C'][2]))
            for m in METHODS:
                totals,values,ledger,ns=pred[m]
                stamp=perf_counter_ns()
                best=min(range(len(opts)),key=lambda i:(totals[i],i!=j,opts[i].node))
                elapsed=perf_counter_ns()-stamp
                cost.update({m+'_branches':len(ledger)*len(opts),m+'_steps':sum(x[2] for x in ledger)*len(opts),
                             m+'_ns':a_ns+setup_ns+ns+elapsed,m+'_first':opts[best].node})
            effort.append(cost)
        _,r,_=env.step(a)
        path.append(dict(**key,time=obs.time,order=a.order,task=a.task,eft=a.node,reward=r,a_ns=a_ns))
    f=completed(env)
    assert all(r['flows']==' '.join(map(str,f)) for r in candidates if r['node']==r['eft'])
    assert sum(r['C_steps']-r['Bstep_steps'] for r in effort)==carry>=0
    return candidates,effort,path


def execute(split):
    check()
    assert split in ('freeze','test')
    code={f:sha(ROOT/f) for f in ('common.py','predict.py','experiment.py','config.json','protocol.md')}
    if split=='test':
        frozen=meta('frozen')
        assert frozen['code']==code and frozen['source']==sha(OUT/'freeze_candidates.csv')
    save(split+'_run',dict(commit=head(),code=code,system=platform.platform(),python=platform.python_version(),
         cpu=next(x.strip() for x in open('/proc/cpuinfo') if x.startswith('model name'))))
    jobs=[r for r in read('inputs') if r['split']==split]
    output=[[],[],[]]
    with get_context('fork').Pool(CFG['workers'],initializer=initialize,
                         initargs=(bank(),meta('development')['mean'])) as pool:
        for i,part in enumerate(pool.imap(case,jobs),1):
            for g,data in zip(output,part,strict=True):
                g.extend(data)
            if i%12==0:
                print(split,i,len(jobs),[len(g) for g in output],flush=True)
    for name,data in zip(['candidates','effort','path'],output,strict=True):
        table(OUT/f'{split}_{name}.csv',data)


if __name__=='__main__':
    execute(sys.argv[1])
