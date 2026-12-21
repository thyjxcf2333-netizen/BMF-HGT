"""Independent supplementary optimality checks; no retraining or test selection."""
from dataclasses import asdict
from multiprocessing import get_context
from statistics import mean,stdev
from .common import OUT,get_cases,table,dump,commit
from .dag import L,P,read
from .env import MEC,transfer
from .baselines import play,rule,branch,exact

DEST=OUT/'certificates'


def bound(s):
    """Relax future contention and minimize time and energy independently.

    Completion estimates are indexed by task and possible location. Each incoming
    dependency can pick its best predecessor location independently. All resource
    calendars may be reused for free by every unscheduled task. Neither relaxation
    can increase the minimum achievable cost.
    """
    eft=[]
    energy=s.energy.copy()
    ends=s.latency.copy()
    for i,t in enumerate(s.jobs):
        u=t.ue
        if s.at[i]:
            e=s.at[i]
            eft.append({e.node:e.finish})
            continue
        times={}
        joules=[]
        for m in s.nodes(i):
            ready=s.now
            data=0.
            extra=0.
            for j,b in t.parents:
                ready=max(ready,min(eft[j].values()))
                data=max(data,min(f+transfer(k,m,b)[0] for k,f in eft[j].items()))
                extra+=min(transfer(k,m,b)[1] for k in eft[j])
            if m:
                up,tx=transfer(0,m,t.bits)
                arrival=max(ready,s.up[u][m-1])+up
                start=max(arrival,data,min(s.cores[m-1]))
                times[m]=start+t.cycles/P['edge_core_cycles_per_s']
                extra+=tx
            else:
                times[m]=max(ready,data,s.local[u])+t.cycles/P['local_cycles_per_s']
                extra+=P['kappa']*P['local_cycles_per_s']**P['zeta']*(t.cycles/P['local_cycles_per_s'])
            if not s.children[i]:
                extra+=transfer(m,0,t.result)[1]
            joules.append(extra)
        eft.append(times)
        energy[u]+=min(joules)
        if not s.children[i]:
            ends[u]=max(ends[u],min(f+transfer(m,0,t.result)[0] for m,f in times.items()))
    return mean(P['latency_weight']*ends[u]/t+P['energy_weight']*energy[u]/e
                for u,(t,e) in enumerate(s.den))


def solve(ins):
    s=MEC(ins)
    assert s.ready_mode=='completed'
    choices=[play(MEC(ins),rule(s,m)) for m in ('Remote','HEFT')]
    best=min(choices,key=lambda v:v.info()['objective'])
    incumbent=best.info()['objective']
    count=0
    def dfs(env):
        nonlocal count,best,incumbent
        if count>=L['exact_max_states']:
            raise OverflowError
        count+=1
        if env.done:
            value=env.info()['objective']
            if value<incumbent:
                best,incumbent=env,value
        elif bound(env)<=incumbent+1e-12:
            for i in env.ready():
                for m in reversed(env.nodes(i)):
                    dfs(branch(env,i,m))
    try:
        dfs(s)
    except OverflowError:
        return None,count
    best.audit()
    return best,count


def run():
    DEST.mkdir(parents=True,exist_ok=False)
    rows=[]
    summaries=[]
    for n in L['tasks']:
        cases=get_cases(n,'test')
        with get_context('fork').Pool(4) as pool:
            pairs=pool.map(solve,cases,chunksize=1)
        for ins,(env,count) in zip(cases,pairs):
            traces=read(OUT/'evaluation/traces'/f'{n}_{ins.seed}.json')
            row=dict(tasks=n,seed=ins.seed,visited=count,certified=int(env is not None),
                     latency_ms='',energy_j='',cost='',ppo_minus_best='')
            if env:
                obj=env.info()['objective']
                replay=MEC(ins)
                for event in env.events:
                    replay.step(event.task,event.node)
                replay.audit()
                assert replay.info()==env.info()
                for name,events in traces.items():
                    test=MEC(ins)
                    for e in events:
                        test.step(e['task'],e['node'])
                    test.audit()
                    delta=test.info()['objective']-obj
                    assert delta>=-1e-10
                    if name=='Optimal':
                        assert abs(delta)<1e-10
                    if name=='JSO-PPO':
                        row['ppo_minus_best']=delta
                row.update(latency_ms=mean(env.latency)*1000,energy_j=mean(env.energy),cost=obj)
                dump(DEST/f'{n}_{ins.seed}.json',[asdict(e) for e in env.events])
            rows.append(row)
        block=[r for r in rows if r['tasks']==n and r['certified']]
        out=dict(tasks=n,solved=len(block),total=len(cases))
        for k in ('latency_ms','energy_j','cost','ppo_minus_best'):
            values=[r[k] for r in block]
            out[k]=mean(values) if len(block)==len(cases) else ''
            out[k+'_sd']=stdev(values) if len(block)==len(cases) else ''
        summaries.append(out)
        print(out)
    table(DEST/'cases.csv',rows)
    table(DEST/'summary.csv',summaries)
    dump(DEST/'metadata.json',dict(commit=commit(),budget=L['exact_max_states']))


if __name__=='__main__':
    run()
