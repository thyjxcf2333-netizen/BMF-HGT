"""Node-only planning from the visible P1 observation; no private scenario input."""
from random import Random
from time import perf_counter
from src.action_value.common import ROOT, choose, alternatives, predict, read
from src.env import shortest
from src.phase44.common import CFG as P1CFG, Active

CFG=read(ROOT/'configs/lookahead.json')


def candidates(x,a,limit):
    opts=alternatives(x,a)
    if len(opts)<=limit:
        return opts
    task=next(o for o in x.orders if o.id==a.order).tasks[a.task]
    other=a if a!=opts[0] else min(opts[1:],key=lambda b:(sum(x.plant.timing(task,b.node)),b))
    return [opts[0],other]


def sampled_worlds(x,step,count):
    # Common random numbers per visible state and repetition. No episode RNG.
    if not count:
        return [None]
    jitter=P1CFG['jitter']
    worlds=[]
    for m in range(count):
        rng=Random(f"lookahead/{CFG['seed']}/{step}/{x.time}/{m}")
        worlds.append(tuple(tuple(rng.randint(1000-jitter,1000+jitter) for _ in o.tasks)
                            for o in x.orders))
    return worlds


def project(x,a,net,continuation,scale,remember):
    if scale is None:
        env=predict(x)
    else:
        env=Active.predict(x,scale)
        env._agv_free=list(x.agv_history)
    path=[]
    count=0
    while not env.done:
        if count:
            a=shortest(obs) if continuation=='short' else choose(net,obs)
            if remember:
                path.append((obs,a))
        obs,_,_=env.step(a)
        count+=1
    flows=env.flow_times
    return sum(flows.values()),count,{s:(b,sum(flows[o.id] for o in s.orders)) for s,b in path}


class Planner:
    def __init__(self,name,net):
        self.name=name
        self.net=net
        self.cache={}
        self.eligible=0
        self.step=0

    def __call__(self,x):
        self.step+=1
        a=choose(self.net,x)
        limit,continuation,count,trigger=CFG['plans'][self.name]
        opts=candidates(x,a,limit)
        info=dict(original=a,options=opts,simulations=0,steps=0,reused=0,values=[],search_s=0.)
        if not opts:
            return a,info
        self.eligible+=1
        if (trigger=='alternate' and self.eligible%2==0) or (trigger=='edge_cache' and a==opts[0]):
            return a,info
        start=perf_counter()
        remember=trigger in ('cache','edge_cache')
        hit=self.cache.get(x) if remember else None
        worlds=sampled_worlds(x,self.step,count)
        paths=[]
        for b in opts:
            total=0
            if hit and hit[0]==b:
                total=hit[1]
                path=self.cache
                info['reused']+=1
            else:
                for world in worlds:
                    cost,n,path=project(x,b,self.net,continuation,world,remember)
                    info['simulations']+=1
                    info['steps']+=n
                    total+=cost
            paths.append(path)
            info['values'].append(total/len(worlds))
        idx=min(range(len(opts)),key=lambda k:(info['values'][k],opts[k]!=a,opts[k].node))
        if remember:
            self.cache=paths[idx]
        info['search_s']=perf_counter()-start
        return opts[idx],info


class Immediate:
    """No rollout. Minimize nominal response for exactly the same selected task."""
    def __init__(self,net):
        self.net=net

    def __call__(self,x):
        a=choose(self.net,x)
        opts=alternatives(x,a)
        if not opts:
            return a,dict(original=a,options=[])
        task=next(o for o in x.orders if o.id==a.order).tasks[a.task]
        b=min(opts,key=lambda b:(sum(x.plant.timing(task,b.node)),b!=a,b.node))
        return b,dict(original=a,options=opts)
