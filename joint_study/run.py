"""Interventions and closed episodes use unmodified P1. No labels enter probe()."""
from copy import deepcopy
from time import perf_counter_ns as ns
from math import comb
from itertools import chain
import resource
from .common import *
from src.env.engine import Action


def events(env):
    # Full event table after termination, sorted by order ID, then task.
    obs=env.observe()
    return dict(arrivals=' '.join(str(o.arrival) for o in obs.orders),
        traces=';'.join(','.join(map(str,(r.kind,r.ready,r.assigned,r.resource,r.uploaded,r.start,r.end,r.done))) for r in obs.tasks))


def fork(env,b):
    sim=deepcopy(env)
    path=[]
    x=b
    while True:
        path.append(','.join(map(str,(sim.time,*x))))
        obs,_,done=sim.step(x)
        if done:
            break
        x=EFT(obs)
    flows=completed(sim)
    return sum(flows),dict(flows=' '.join(map(str,flows)),suffix=';'.join(path),**events(sim))


def token(b):
    return '.'.join(map(str,b))


def oldpairs():
    data=read('historical.csv')
    pairs=[]
    def key(r):
        return r['load'],int(r['case']),int(r['step'])
    for r in data:
        if float(r['D'])<=0:
            continue
        l,i,k=key(r)
        u=min((x for x in data if x['load']==l and int(x['extra']) and float(x['D'])==0),
               key=lambda x:(abs(int(x['n'])-int(r['n'])),abs(int(x['step'])-k),abs(int(x['case'])-i),key(x)))
        pairs.append(dict(load=l,case=i,step=k,n=r['n'],control=key(u)[1],at=key(u)[2],size=u['n']))
    assert len(pairs)==43
    return pairs


def single(sc,key,take):
    env=Simulator(sc)
    records,raw=[],[]
    for k in range(K):
        obs=env.observe()
        a=EFT(obs)
        if k in take:
            independent(obs)
            stamp=ns()
            base,s,p,sel,count,steps=probe(obs)
            elapsed=ns()-stamp
            assert base==a and obs==env.observe()
            prefix=dict(**key,step=k,time=obs.time,arrived=len(obs.orders))
            truth={}
            for b in sorted(s['J']):
                truth[b],detail=fork(env,b)
                raw.append(dict(**prefix,action=token(b),original=int(a==b),N=int(b in s['N']),T=int(b in s['T']),
                    predicted_sum=p[b] if count else '',real_sum=truth[b],**detail))
            opt={m:choose(g,truth,a,s['U']) for m,g in s.items()}
            extra=s['J']-s['U']
            y=truth[opt['J']]
            ties=sum(t==y for t in truth.values())
            size=len(truth)
            # Uniform subset of union size always includes the original action.
            miss=0 if truth[a]==y else comb(len(extra),ties)/comb(size-1,ties)
            row=dict(**prefix,n=size,extra=len(extra),tasks=len(s['T']),nodes=len(s['N']),
                base=token(a),branches=count,sim_steps=steps,ns=elapsed,
                true_steps=size*(K-k),miss_null=miss,flow=truth[a]/N,
                A=(truth[a]-truth[opt['N']])/N,B=(truth[a]-truth[opt['T']])/N,
                C=(truth[a]-y)/N,D=(truth[opt['U']]-y)/N,
                predicted_D=(p[sel['U']]-p[sel['J']])/N,union=token(opt['U']),
                outside=token(choose(extra,truth,a,s['U'])) if extra else '')
            for m,b in sel.items():
                row['pick_'+m]=token(b)
                row['gain_'+m]=(truth[a]-truth[b])/N
            records.append(row)
        env.step(a)
    f=completed(env)
    assert all(r['flow']==sum(f)/N for r in records)
    return records,raw


def closed(sc,key):
    episodes,actions=[],[]
    methods=list('RTNJU')
    Random(f"{CFG['run_order']}/{key['load']}/{key['case']}").shuffle(methods)
    for m in methods:
        env=Simulator(sc)
        sims=steps=0
        for k in range(K):
            t0=ns()
            obs=env.observe()
            t1=ns()
            if m=='R':
                b=a=EFT(obs)
                nc=1
                nb=h=0
                n=None
            else:
                a,s,values,sel,nb,h=probe(obs)
                b=sel[m]
                nc=len(s[m])
                n=len(s['J'])
            t2=ns()
            all_act=list(obs.actions())
            assert b in all_act
            if n is None:
                n=len(all_act)
            sims+=nb
            steps+=h
            t3=ns()
            _,reward,_=env.step(b)
            t4=ns()
            actions.append(dict(**key,method=m,step=k,time=obs.time,legal=n,allowed=nc,
                sims=nb,sim_steps=h,base=token(a),chosen=token(b),reward=reward,
                observe_ns=t1-t0,policy_ns=t2-t1,ns=t2-t0,env_ns=t4-t3))
        f=completed(env)
        episodes.append(dict(**key,method=m,flow=env.mean_flow,sims=sims,sim_steps=steps,
                 flows=' '.join(map(str,f)),**events(env)))
    return episodes,actions


def work(job):
    split,row,take=job
    key=dict(load=row['load'],case=int(row['case']))
    sc=scene(key['load'],key['case'])
    assert signature(sc)==row['signature']
    if split=='closed':
        x,y=closed(sc,key)
        steps=sum(r['sim_steps']+K for r in x)
    else:
        x,y=single(sc,key,take)
        steps=K+sum(r['sim_steps']+r['true_steps'] for r in x)
    return x,y,steps,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def code():
    return {p:sha(ROOT/p) for p in ('run.py','stats.py','traces.py')}


def execute(split):
    verify()
    start=time.monotonic()
    previous=['history','dev','freeze','test','closed']
    done=[meta(s) for s in previous[:previous.index(split)]]
    if split in ['test','closed']:
        assert meta('sealed')['source']==code()
        assert all(sha(OUT/f)==v for f,v in meta('sealed')['data'].items())
    jobs=[]
    if split=='history':
        pairs=oldpairs()
        if (OUT/'matches.csv').exists():
            assert read('matches.csv')==[{k:str(v) for k,v in r.items()} for r in pairs]
        else:
            write('matches.csv',pairs)
        bycase=defaultdict(set)
        for r in pairs:
            bycase[r['load'],r['case']].add(r['step'])
            bycase[r['load'],r['control']].add(r['at'])
        for (l,i),take in sorted(bycase.items()):
            jobs.append((split,dict(load=l,case=i,signature=signature(scene(l,i))),take))
    else:
        for r in read('inputs.csv'):
            if r['split']==split:
                rng=Random(f"{CFG['sample_seed']}/{r['case']}")
                h=CFG['stride']
                jobs.append((split,r,{k+rng.randrange(h) for k in range(0,K,h)}))
    used=meta('preflight')['steps']+sum(r['steps'] for r in done)
    elapsed=meta('preflight')['seconds']+sum(r['seconds'] for r in done)
    results=[]
    with get_context('fork').Pool(CFG['workers']) as pool:
        for x in pool.imap(work,jobs):
            results.append(x)
            assert used+sum(r[2] for r in results)<CFG['budget_steps']
            assert time.monotonic()-start+elapsed<CFG['wall_s']
            if len(results)%32==0:
                print(split,len(results),'/',len(jobs),flush=True)
    x,y,steps,rss=zip(*results)
    write(split+'.csv.gz' if split=='closed' else split+'.csv',list(chain.from_iterable(x)))
    write(split+('_actions' if split=='closed' else '_events')+'.csv.gz',list(chain.from_iterable(y)))
    summary=dict(commit=head(),episodes=len(jobs),steps=sum(steps),max_worker_kib=max(rss),
                 seconds=time.monotonic()-start)
    save(split,summary)
    print(split,summary,flush=True)

if __name__=='__main__':
    execute(sys.argv[1])
