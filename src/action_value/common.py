"""P1 counterfactual study. Policy inputs never include the private scenario."""
import json
import os
from pathlib import Path
from statistics import mean

import torch
from src.hgt_ppo.experiment import ROOT, build, restore, digest, git, save, table
from src.concurrency.scenario import generate
from src.phase44.common import Active, predict, signature
from src.env import Action, Simulator
from src.env.audit import audit

CFG=json.loads((ROOT/'configs/action_value.json').read_text())
OUT=Path(os.environ.get('ACTION_VALUE_OUT',ROOT/'reports/action_value'))
WEIGHT=ROOT/'reports/hgt_ppo/pilot/train/full.pt'
N=CFG['scene']['n']


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(CFG['seed'])


def cases(group):
    start,stop=CFG[group]
    return range(start,stop+1)


def read(path):
    return json.loads(path.read_text())


def scene(s):
    return generate(seed=s,**CFG['scene'])


def actor():
    return restore(WEIGHT,'full')


def choose(net,x):
    opts=list(x.actions())
    if len(opts)==1:
        return opts[0]
    g=build(x)
    pi,_=net([g])
    a=g.actions[int(pi.logits[0].argmax())]
    assert a in opts
    return a


def alternatives(x,a):
    """Hold the selected job fixed, vary only the execution node."""
    station=next(o.station for o in x.orders if o.id==a.order)
    opts=sorted(b for b in x.actions() if b[:2]==a[:2])
    local=Action(a.order,a.task,station)
    return [local]+[b for b in opts if b!=local] if local in opts and len(opts)>1 else []


def outcome(env):
    assert env.done
    # Current and completed orders, including the visible history of projected branches.
    obs=Simulator.observe(env)
    values={j:[f,0,0,0,0] for j,f in env.flow_times.items()}
    for t in obs.tasks:
        row=values[t.order]
        if t.kind=='C':
            row[1]+=t.assigned-t.ready
            row[2]+=t.start-t.uploaded
        else:
            row[3 if t.kind=='M' else 4]+=t.start-t.ready
    return values


def targets(base,edge,j):
    delta=[sum(edge[o][k]-base[o][k] for o in base if o!=j) for k in range(5)]
    own=edge[j][0]-base[j][0]
    return [delta[1]+delta[2],(delta[0]+own)/N,delta[0],own,delta[3]+delta[4],delta[2]]


def finish(env,action,net):
    trajectory=[]
    while not env.done:
        x=env.observe()
        a=action if not trajectory else choose(net,x)
        _,r,_=env.step(a)
        trajectory.append([x.time,*a,r])
    return dict(steps=trajectory,orders=outcome(env))


def visible(net,x,opts):
    # Nominal, visible-only open-loop projection using the same greedy continuation.
    outcomes=[finish(predict(x),a,net)['orders'] for a in opts]
    return [targets(outcomes[0],y,opts[0].order) for y in outcomes[1:]]


def verify(sc,steps,out):
    sim=Simulator(sc)
    for t,j,i,k,r in steps:
        assert sim.time==t and sim.step((j,i,k))[1]==r
    audit(sim)
    assert outcome(sim)=={int(j):v for j,v in out.items()}
    assert len(steps)==4*N and sim.total_reward==-sum(v[0] for v in out.values())
    return sim.mean_flow
