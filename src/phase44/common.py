"""Scenario adapter for the existing P1 kernel. Keep the event engine untouched."""
from dataclasses import dataclass, asdict
from random import Random
from pathlib import Path
from hashlib import sha256
import json,resource,csv,sys,platform
from src.env import CPU, Task, Order, Scenario, Plant, Observation, Simulator, shortest
from src.env.__main__ import ROOT,git
from src.env.audit import audit

BASE=ROOT/'runs/phase44'
CFG=json.loads((ROOT/'configs/phase44/scenarios.json').read_text())

def save(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(p)

def table(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def metadata(stage,name):
    out=BASE/str(stage)
    out.mkdir(exist_ok=True,parents=True)
    save(out/(name+'_meta.json'),dict(commit=git('rev-parse','HEAD'),command=sys.argv,
        cpu=next(line.strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in line),
        os=platform.platform(),python=platform.python_version(),config=CFG,
        files={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest()
               for d in (ROOT/'src',ROOT/'configs/phase44') for p in sorted(d.rglob('*'))
               if p.suffix in ('.py','.json')}))
    return out

def cases(group):
    if group=='first':
        return [(n,c,m,s) for n in CFG['orders'][:-1] for c in CFG['levels']
                for m in CFG['modes'] for s in CFG['seeds']]
    if group=='stress':
        return [(2000,c,m,CFG['stress'][0]) for c in CFG['levels'] for m in CFG['modes']]
    if group=='focus':
        return [(1000,c,m,s) for c in ('C3','C4') for m in CFG['modes'] for s in CFG['extra']]
    raise ValueError(group)

def scene(n,c,m,seed):
    assert c in CFG['levels'] and m in CFG['modes']
    stations=CFG['stations']
    ne=CFG['base_edge'] if m=='A' else (stations+CFG['base_edge'])*n//100-stations
    assert ne>=2
    ls,es=(CFG['hot_local'],CFG['hot_edge']) if c=='C4' else (CFG['local_speed'],CFG['edge_speed'])
    plant=Plant(tuple(CPU(ls[i%2]) for i in range(stations)),
                tuple(CPU(es[i%2],0,10,20) for i in range(ne)),CFG['agvs'])
    rng,arrival,noise=[Random(f'v44/{seed}/{x}') for x in ('work','arrival','duration')]
    # C3 and C4 use the same DAG. In C4 the two intermediate transforms
    # require different edge capabilities. Local execution always remains legal.
    groups=[tuple(range(k,ne,2)) if c=='C4' else None for k in range(2)]
    orders,scales=[],[]
    for j in range(n):
        a,b,d,e=[rng.randint(*CFG['work']) for _ in range(4)]
        t,l,u=rng.randint(3,10),rng.randint(2,9),rng.randint(3,10)
        z=[noise.randint(1000-CFG['jitter'],1000+CFG['jitter']) for _ in range(7)]
        if c=='C1':
            tasks=(Task('C',a+b,(),18,4),Task('M',t,(0,)),Task('L',l,(1,)),
                   Task('C',d+e,(2,),18,4),Task('M',u,(3,)))
            z=[z[k] for k in (0,2,3,5,6)]
        else:
            chain=c=='C2'
            tasks=(Task('C',a,(),9,2),Task('C',b,(0,),9,2,edges=groups[0]),
                   Task('M',t,(1,) if chain else (0,)),Task('L',l,(2,) if chain else (0,)),
                   Task('C',d,(3,) if chain else (1,2),9,2,edges=groups[1]),
                   Task('C',e,(4,) if chain else (3,4),9,2),Task('M',u,(5,)))
        orders.append(Order(j,int(arrival.random()*n*100/CFG['load']),j%stations,tasks))
        scales.append(tuple(z))
    return Scenario(plant,tuple(orders),tuple(scales))

def describe(sc):
    tasks=sc.orders[0].tasks
    depth=[]; chain=[]
    for t in tasks:
        depth.append(1+max((depth[p] for p in t.parents),default=0))
        chain.append(int(t.kind=='C')+max((chain[p] for p in t.parents),default=0))
    return dict(cpu=len(sc.plant.local)+len(sc.plant.edge),tasks=len(tasks),
                compute=sum(t.kind=='C' for t in tasks),depth=max(depth),compute_depth=max(chain),
                forks=sum(sum(i in t.parents for t in tasks)>1 for i in range(len(tasks))),
                joins=sum(len(t.parents)>1 for t in tasks),
                arrivals=len({o.arrival for o in sc.orders}),load=CFG['load'],
                **{k:sum(t.work for o in sc.orders for t in o.tasks if t.kind==k) for k in 'CML'})

@dataclass(frozen=True)
class Visible(Observation):
    agv_history: tuple

class Active(Simulator):
    """P1 observation projection only. Completed orders add a common constant to rollouts."""
    full=False
    def observe(self):
        if self.full:
            return super().observe()
        orders=tuple(self._orders[j] for j in sorted(self._active))
        tasks=tuple(self._records[o.id,i] for o in orders for i in range(len(o.tasks)))
        return Visible(self.time,self.plant,orders,tasks,tuple(self._agv_free))

    def check(self):
        self.full=True
        audit(self)

def predict(obs):
    b=Active.predict(obs)
    b._agv_free=list(obs.agv_history)
    return b

def cost(obs,a):
    b=predict(obs)
    x,_,_=b.step(a)
    while not b.done:
        x,_,_=b.step(shortest(x))
    return b.mean_flow

def pool(obs):
    jobs={o.id:o for o in obs.orders}
    def key(a):
        return sum(obs.plant.timing(jobs[a.order].tasks[a.task],a.node)),a
    return tuple(sorted(obs.actions(),key=key)[:CFG['pool']])

def choose(obs,actions):
    return min(actions,key=lambda a:(cost(obs,a),a)) if len(actions)>1 else actions[0]

def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

def signature(sc):
    # Reproduce exact scenario from (version,n,c,m,seed) and validate immutable content.
    return sha256(repr(sc).encode()).hexdigest()

def summary(sc,key,method,env,elapsed,steps):
    env.check()
    n,c,m,s=key
    desc=describe(sc)
    assert steps==n*desc['compute']
    return dict(n=n,c=c,mode=m,seed=s,method=method,flow=env.mean_flow,
                throughput=n/(env.time-min(o.arrival for o in sc.orders)),
                ms=elapsed*1000/steps,peak_mib=memory(),steps=steps,**desc,sha=signature(sc))
