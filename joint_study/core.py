"""Public decision functions. No access to hidden arrivals or service draws."""
from collections import defaultdict
from eft_study.base import EFT,plan,visible_work
from src.env.engine import Action


def sets(obs):
    a=EFT(obs)
    orders={o.id:o for o in obs.orders}
    waits=defaultdict(list)
    for r in obs.tasks:
        if r.kind=='C' and r.assigned is not None and r.start is None:
            u,w,_=obs.plant.timing(orders[r.order].tasks[r.task],r.resource)
            waits[r.resource].append((r.assigned+u,r.order,r.task,w))
    def finish(x):
        u,w,d=obs.plant.timing(orders[x.order].tasks[x.task],x.node)
        start=obs.time+u
        clock=obs.time
        for t,j,i,length in sorted(waits[x.node]):
            if (t,j,i)>=(start,x.order,x.task):
                break
            clock=max(clock,t)+length
        return max(clock,start)+w+d,x.node
    all_actions=list(obs.actions())
    tasks=defaultdict(list)
    for x in all_actions:
        tasks[x[:2]].append(x)
    t={min(v,key=finish) for v in tasks.values()}
    n=set(tasks[a[:2]])
    assert t&n=={a}
    return a,dict(R={a},N=n,T=t,U=t|n,J=set(all_actions))


def choose(actions,costs,a,union):
    return min(actions,key=lambda b:(costs[b],b!=a,b not in union,b))


def probe(obs):
    a,s=sets(obs)
    opts=sorted(s['J'])
    if len(opts)==1:
        return a,s,{a:0},dict.fromkeys(s,a),0,0
    _,steps,vals=plan(obs,a,opts)
    assert steps==visible_work(obs)*len(opts)
    v=dict(zip(opts,(int(x.split(':')[1]) for x in vals.split()),strict=True))
    picks={k:choose(g,v,a,s['U']) for k,g in s.items()}
    return a,s,v,picks,len(opts),steps


def independent(obs):
    # Direct feasibility by task ancestry and physical resource state.
    busy={r.resource for r in obs.tasks if r.kind=='C' and r.start is not None and r.end is None}
    rec={(r.order,r.task):r for r in obs.tasks}
    options=set()
    for o in obs.orders:
        for i,t in enumerate(o.tasks):
            if t.kind!='C' or rec[o.id,i].assigned is not None or not all(rec[o.id,p].done is not None for p in t.parents):
                continue
            nodes={o.station}
            if not t.local_only:
                nodes.update(len(obs.plant.local)+k for k in range(len(obs.plant.edge))
                             if t.edges is None or k in t.edges)
            options.update(Action(o.id,i,j) for j in nodes-busy)
    assert options==set(obs.actions())
    order={o.id:o for o in obs.orders}
    first=min(options,key=lambda x:(rec[x[:2]].ready,order[x.order].arrival,*x[:2]))
    assert first[:2]==EFT(obs)[:2]
