"""Only frozen P1 public interfaces are used for decisions."""
import csv
import json
import os
import hashlib
import subprocess
from pathlib import Path
from collections import Counter
from bisect import bisect_left
from src.concurrency.scenario import generate
from src.concurrency.dispatch import Dispatch
from src.phase44.common import signature, table
from src.env import Simulator
from src.env.audit import audit

ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('EFT_OUT', ROOT/'records'))
CFG=json.loads((ROOT/'config.json').read_text())
LOADS=list(CFG['loads'])
IDS={s:list(range(CFG[s][0],sum(CFG[s]))) for s in ('dev','test')}
N=CFG['orders']
K=N*4
EFT=Dispatch('fcfs')


def head():
    return subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name,data):
    path=OUT/(name+'.json')
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)


def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def meta(name):
    return json.loads((OUT/(name+'.json')).read_text())


def scene(load,case):
    return generate(N,case,CFG['edges'],**CFG['loads'][load])


def check():
    lock=meta('lock')
    assert CFG==lock['config'] and sha(OUT/'inputs.csv')==lock['inputs']
    for name,h in lock['frozen'].items():
        assert sha(ROOT.parent/name)==h


def completed(env):
    audit(env)
    assert len(env.flow_times)==N and env.total_reward==-sum(env.flow_times.values())
    return [env.flow_times[j] for j in range(N)]


def options(obs,a):
    return [b for b in obs.actions() if b[:2]==a[:2]]


def visible_work(obs):
    return sum(r.kind=='C' and r.assigned is None for r in obs.tasks)


def bucket(size,remain):
    return f"{size}-{bisect_left(CFG['cost_bins'],remain)}"


def features(obs,a,opts):
    """EFT arrival-order queue, only current observations. No access to simulation internals."""
    orders={o.id:o for o in obs.orders}
    o=orders[a.order]
    task=o.tasks[a.task]
    queues={b.node:[] for b in opts}
    active=set()
    ready=set()
    busy=uploading=manufactured=production=machine_busy=machine_wait=0
    for r in obs.tasks:
        if r.done is None:
            active.add(r.order)
        if r.kind=='M':
            production+=int(r.done is not None and r.task==2)
            manufactured+=int(r.order==a.order and r.done is not None)
            if orders[r.order].station==o.station:
                machine_busy+=int(r.start is not None and r.end is None)
                machine_wait+=int(r.ready is not None and r.start is None)
        if r.kind!='C':
            continue
        if r.assigned is None:
            if r.ready is not None:
                ready.add((r.order,r.task))
        else:
            if r.resource>=len(obs.plant.local):
                busy+=int(r.start is not None and r.end is None)
                uploading+=int(r.uploaded is None)
            if r.start is None and r.resource in queues:
                up,work,_=obs.plant.timing(orders[r.order].tasks[r.task],r.resource)
                queues[r.resource].append((r.assigned+up,r.order,r.task,work))
    finish={}
    wait={}
    for b in opts:
        u,w,d=obs.plant.timing(task,b.node)
        clock=obs.time
        for t,j,i,length in sorted(queues[b.node]):
            if (t,j,i)>=(obs.time+u,b.order,b.task):
                break
            clock=max(clock,t)+length
        wait[b]=max(0,clock-obs.time-u)
        finish[b]=u+w+d+wait[b]
    assert a==min(opts,key=lambda b:(finish[b],b.node))
    rivals=sum(x.node==a.node and x.order!=a.order for x in obs.actions())
    u,w,d=obs.plant.timing(task,a.node)
    return dict(gap=min(finish[b] for b in opts if b!=a)-finish[a],work=task.work,
                stage=a.task,local_speed=obs.plant.local[o.station].speed,
                edge_choice=int(a.node>=len(obs.plant.local)),alternatives=len(opts),
                active=len(active),ready=len(ready),edge_busy=busy,pending=len(queues[a.node]),
                uploading=uploading,wait=wait[a],rivals=rivals,manufactured=manufactured,
                machine_busy=machine_busy,machine_wait=machine_wait,production=production,
                slack=sum(obs.plant.timing(task,o.station))-finish[a],remaining=visible_work(obs),
                up=u,down=d,process=w,estimate=finish[a])


def trigger(x,rule):
    vals=[(x[name]>threshold)==gt for name,threshold,gt in rule['tests']]
    return any(vals) if rule['op']=='or' else all(vals)


def plan(obs,default,opts):
    """Exactly one nominal visible-order branch per legal role."""
    scores={}
    steps=0
    for first in opts:
        fork=Simulator.predict(obs)
        state,_,done=fork.step(first)
        steps+=1
        while not done:
            state,_,done=fork.step(EFT(state))
            steps+=1
        scores[first]=sum(fork.flow_times.values())
    chosen=min(opts,key=lambda b:(scores[b],b!=default,b.node))
    return chosen,steps,' '.join(f'{a.node}:{v}' for a,v in scores.items())
