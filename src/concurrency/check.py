"""Independent full-history P1 replay and observable dispatch checks."""
from dataclasses import replace
from hashlib import sha256
import json
from multiprocessing import Pool
from statistics import mean
import sys

from src.env import Simulator
from src.env.audit import audit
from src.phase44.common import BASE, ROOT, signature, table, Active
from .scenario import generate, concurrency, OUT, REPORT
from .dispatch import Dispatch

CONFIG = json.loads((ROOT/'configs/concurrency.json').read_text())
WEIGHTS = {'bmf2':BASE/'444/bmf/last.pt','ppo':BASE/'445/ppo/last.pt'}


def replay(path):
    data = json.loads(path.read_text())
    r = data['row']
    case, seed, edges, method = (r[k] for k in ('case','seed','edges','method'))
    n, initial, interval, pause = CONFIG['cases'][case]
    sc = generate(n,seed,edges,initial,interval,pause)
    assert r['signature']==signature(sc)
    assert data['model']==(sha256(WEIGHTS[method].read_bytes()).hexdigest() if method in WEIGHTS else None)
    sim = Simulator(sc)
    assert len(data['actions'])==4*n
    contested = 0
    for t,j,i,node,reward,elapsed,active in data['actions']:
        assert t==sim.time and active==len(sim._active) and elapsed>0
        if case=='high':
            contested += len({a.order for a in sim.feasible_actions()})>1
        _,actual,_ = sim.step((j,i,node))
        assert actual==reward
    audit(sim)
    stats, timeline = concurrency(sc,sim.flow_times)
    assert list(map(list,timeline))==data['timeline']
    assert all(r[k]==v for k,v in stats.items())
    assert sim.mean_flow==r['flow'] and sim.flow_times=={int(j):f for j,f in data['flows'].items()}
    assert r['throughput']==n/(sim.time-min(o.arrival for o in sc.orders))
    assert r['ms']==1000*mean(a[-2] for a in data['actions'])
    assert r['decision_mean']==mean(a[-1] for a in data['actions'])
    # Diagnostics only. Recovered after completion, never passed to any policy.
    logistics=[t for t in sim.observe().tasks if t.kind=='L']
    return dict(case=case,edges=edges,seed=seed,method=method,steps=4*n,
                simultaneous_legal_orders_share_high=contested/(4*n) if case=='high' else '',
                agv_busy=sum(t.end-t.start for t in logistics)/(sc.plant.agvs*(sim.time-timeline[0][0])),
                agv_wait=mean(t.start-t.ready for t in logistics))


def invariance():
    for edges in (2,4):
        sc = generate(100,510007,edges,50,3,50)
        altered = replace(sc,orders=tuple(replace(o,arrival=o.arrival+999) if o.arrival>=50 else o
                                         for o in sc.orders))
        for name in ('fcfs','heft'):
            a,b = Active(sc),Active(altered)
            left,right = Dispatch(name),Dispatch(name)
            while max(a.time,b.time)<50:
                assert a.observe()==b.observe()
                x,y = left(a.observe()),right(b.observe())
                assert x==y
                a.step(x)
                b.step(y)
            assert min(a.time,b.time)>=50


def validate(group):
    invariance()
    replicate = group.endswith('_replication')
    groups = (group,) if replicate else (group,group+'_extra')
    files = sorted(p for g in groups for p in (OUT/g).glob('*.json'))
    assert len(files)==(50 if replicate else 125)
    with Pool(12) as pool:
        rows=pool.map(replay,files)
    table(REPORT/(group+'_audit.csv'),rows)
    print(group,len(rows),sum(r['steps'] for r in rows),'P1 steps verified, future perturbation passed')


if __name__=='__main__':
    validate(sys.argv[1])
