"""Paired evaluation. The three live policies have access to Observation only."""
from copy import deepcopy
from multiprocessing import get_context
from random import Random
from time import perf_counter_ns as ns,monotonic
import platform,resource,sys
from .common import *
from .policy import decide,condition
from joint_study.core import sets,probe,independent
from joint_study.run import events,token
from src.env import Simulator
from eft_study.base import EFT,visible_work
RULE=tuple(C[k] for k in ('window','dense','quiet'))


def init(counter,limit,expires):
    global USED,LIMIT,EXPIRES
    USED,LIMIT,EXPIRES=counter,limit,expires


def reserve(n):
    assert monotonic()<EXPIRES
    with USED.get_lock():
        if USED.value+n>LIMIT:
            raise RuntimeError('step cap')
        USED.value+=n


def after(sim,b):
    path=[]
    while True:
        path.append(','.join(map(str,(sim.time,*b))))
        obs,_,done=sim.step(b)
        if done:
            break
        b=EFT(obs)
    return ';'.join(path)


def conditions(obs):
    fire,seen,gap=condition(obs,*RULE)
    busy={r.resource for r in obs.tasks if r.kind=='C' and r.start is not None and r.end is None}
    machines=sum(r.kind=='M' and r.start is not None and r.end is None for r in obs.tasks)
    return dict(time=obs.time,arrived=len(obs.orders),seen=seen,gap=gap,dense=int(seen>=C['dense']),
            quiet=int(gap>=C['quiet']),target=int(fire),active=len({r.order for r in obs.tasks if r.done is None}),
            ready=sum(r.kind=='C' and r.ready is not None and r.assigned is None for r in obs.tasks),
            remaining=visible_work(obs),free_cpu=len(obs.plant.local)+len(obs.plant.edge)-len(busy),
            free_m=len(obs.plant.local)-machines)


def intervention(env,sc,identity):
    """Shadow analysis only. Truth and no-more-arrivals never feed a closed decision."""
    obs=env.observe()
    independent(obs)
    a,s=sets(obs)
    extra=len(s['J']-s['U'])
    row=dict(**identity,**conditions(obs),legal=len(s['J']),extra=extra,base=token(a))
    if not extra:
        return (dict(**row,forecast=0.,D=0.,alarm=0,hit=0,J='',U='',net=0.,
                fixed_with='',fixed_without='',future_effect='',steps=0),[])
    n=len(s['J'])
    forecast_steps=n*visible_work(obs)
    cost=forecast_steps+n*(K-identity['step'])
    reserve(cost)
    _,_,p,pick,_,steps=probe(obs)
    assert steps==forecast_steps and obs==env.observe()
    j,u=pick['J'],pick['U']
    alarm=p[u]>p[j]
    assert alarm==(u!=j)
    label={}
    selected={}
    records=[]
    for b in sorted(s['J']):
        sim=deepcopy(env)
        path=after(sim,b)
        f=completed(sim)
        assert len(path.split(';'))==K-identity['step']
        label[b]=sum(f)
        if b in (j,u):
            selected[b]=f
        records.append(dict(**identity,action=token(b),in_U=int(b in s['U']),predicted=p[b],
            total=label[b],flows=' '.join(map(str,f)),suffix=path,**events(sim)))
    bonus=(min(label[b] for b in s['U'])-min(label.values()))/N
    delta=(label[u]-label[j])/N
    real=removed=effect=''
    if alarm:
        real=sum(selected[u][o.id]-selected[j][o.id] for o in obs.orders)/len(obs.orders)
        removed=real
        if len(obs.orders)<N:
            add=2*visible_work(obs)
            reserve(add)
            cost+=add
            diff=[]
            for b in (u,j):
                sim=Simulator.predict(obs,tuple(sc.scale[o.id] for o in obs.orders))
                path=after(sim,b)
                assert len(path.split(';'))==visible_work(obs)
                assert set(sim.flow_times)=={o.id for o in obs.orders}
                assert -sim.total_reward==sum(sim.flow_times.values())
                diff.append(-sim.total_reward)
                rec=next(r for r in records if r['action']==token(b))
                rec['without_flows']=' '.join(f'{i}:{t}' for i,t in sorted(sim.flow_times.items()))
                rec['without_suffix']=path
                rec['without_events']=events(sim)['traces']
            removed=(diff[0]-diff[1])/len(obs.orders)
        effect=real-removed
    for r in records:
        for h in ('without_flows','without_suffix','without_events'):
            r.setdefault(h,'')
    return (dict(**row,forecast=(p[u]-p[j])/N,D=bonus,alarm=int(alarm),hit=int(alarm and bonus>0),
                  J=token(j),U=token(u),net=delta,fixed_with=real,fixed_without=removed,
                  future_effect=effect,steps=cost),records)


def episode(sc,key,m):
    env=Simulator(sc)
    decisions=[]
    reserve(K)
    for k in range(K):
        # Budget reservation outside policy timing. No outcome or future information.
        check=env.observe()
        n=len(list(check.actions()))
        expected=n*visible_work(check) if n>1 and (m=='J' or (m=='S' and condition(check,*RULE)[0])) else 0
        reserve(expected)
        t=ns()
        obs=env.observe()
        a,b,gate_ns,fire,branches,steps=decide(obs,m,RULE)
        dt=ns()-t
        assert expected==steps and obs==check
        independent(obs)
        assert b in set(obs.actions()) and (m!='S' or fire or b==a)
        _,reward,_=env.step(b)
        decisions.append(dict(**key,method=m,step=k,time=obs.time,legal=n,base=token(a),chosen=token(b),
            enabled=int(fire),called=int(branches>0),branches=branches,sim_steps=steps,gate_ns=gate_ns,ns=dt,reward=reward))
    f=completed(env)
    arrivals=[o.arrival for o in env.observe().orders]
    dense=int(sum(x<min(arrivals)+C['window'] for x in arrivals)>=C['dense'])
    total=lambda k:sum(r[k] for r in decisions)
    return (dict(**key,method=m,dense=dense,flow=sum(f)/N,calls=total('called'),multi=sum(r['legal']>1 for r in decisions),
            branches=total('branches'),steps=total('sim_steps'),ms=total('ns')/1e6/K,gate_ms=total('gate_ns')/1e6/K,
            flows=' '.join(map(str,f)),**events(env)),decisions)


def worker(row):
    key=dict(load=row['load'],case=int(row['case']))
    sc=scene(key['load'],key['case'])
    assert signature(sc)==row['signature']
    methods=list('RJS')
    Random(f"{C['order_seed']}/{row['case']}/{row['load']}").shuffle(methods)
    episodes,actions,states,events_raw=[],[],[],[]
    for m in methods:
        ep,steps=episode(sc,key,m)
        episodes.append(ep)
        actions.extend(steps)
    env=Simulator(sc)
    reserve(K)
    for k in range(K):
        r,g=intervention(env,sc,dict(**key,step=k))
        states.append(r)
        events_raw.extend(g)
        env.step(EFT(env.observe()))
    assert ' '.join(map(str,completed(env)))==next(e['flows'] for e in episodes if e['method']=='R')
    return episodes,actions,states,events_raw,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def digests():
    files=['src/env/engine.py','src/env/model.py','src/env/audit.py','src/concurrency/dispatch.py',
        'src/concurrency/scenario.py','src/phase44/common.py','configs/phase44/scenarios.json','eft_study/base.py',
        'eft_study/config.json','joint_study/core.py','joint_study/run.py','joint_study/SHA256SUMS']
    files+=['selective_joint_study/'+x for x in ('policy.py','common.py','run.py','history.py','config.json','protocol.md')]
    return {f:sha(ROOT.parent/f) for f in files}


def run(split):
    assert split in ('pilot','test')
    start=monotonic()
    previous=0
    seconds=0
    if split=='test':
        lock=meta('seal')
        assert lock['code']==digests() and lock['inputs']==sha(OUT/'inputs.csv')
        for f,h in lock['analysis'].items():
            assert sha(ROOT/f)==h
        pilot=meta('pilot')
        previous,seconds=pilot['steps'],pilot['seconds']
        assert previous*33<C['step_cap'] and seconds*33<C['seconds']
    assert not (OUT/(split+'.json')).exists()
    jobs=[r for r in read('inputs.csv') if r['split']==split]
    ctx=get_context('fork')
    counter=ctx.Value('i',0)
    budget=C['step_cap']-previous
    deadline=start+C['seconds']-seconds
    data=[[],[],[],[]]
    rss=0
    with ctx.Pool(C['workers'],initializer=init,initargs=(counter,budget,deadline)) as pool:
        results=pool.imap(worker,jobs)
        for i in range(len(jobs)):
            part=results.next(timeout=deadline-monotonic())
            for g,x in zip(data,part[:4]):
                g.extend(x)
            rss=max(rss,part[4])
            if (i+1)%32==0:
                print(split,i+1,'cases',counter.value,'steps reserved',flush=True)
    assert counter.value==4*K*len(jobs)+sum(r['steps'] for r in data[0]+data[2])
    for name,rows in zip(('episodes.csv','actions.csv.gz','states.csv','events.csv.gz'),data):
        write(split+'_'+name,rows)
    info=dict(commit=head(),seconds=monotonic()-start,steps=counter.value,rss_kib=rss,cases=len(jobs),
              code=digests(),python=platform.python_version(),cpu=next(s.strip() for s in open('/proc/cpuinfo') if s.startswith('model name')))
    save(split,info)
    print(split,len(jobs),'scenes',counter.value,'steps',info['seconds'],'s')


if __name__=='__main__':
    run(sys.argv[1])
