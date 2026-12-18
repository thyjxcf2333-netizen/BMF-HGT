"""Shared settings; no mutation of the P1 or HGT-PPO implementation."""
from pathlib import Path
import json
import os
from random import Random
from statistics import mean
import torch

from src.hgt_ppo.experiment import (CFG, ROOT, Active, generate, build, JointHGT,
    restore, save, table, signature, git, digest)
from src.env import Simulator, Action
from src.env.audit import audit

DATA = Path(os.environ.get('PPO_DIAG_OUT', ROOT/'reports/ppo_diagnosis'))
HIST = ROOT/'reports/hgt_ppo'
VALID = list(range(533001,533017))
ROUNDS = range(9)
MODES = ('joint','frozen')
UNIT = CFG['ppo']['ticks_per_unit']
SCALE = CFG['scene']['n'] * UNIT
assert not set(VALID).intersection(CFG['test_ids']+CFG['train_ids']+list(range(532001,532017)))
assert len(CFG['train_ids'])==16 and CFG['ppo']['episodes_per_update']==2


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def scene(case):
    return generate(seed=case,**CFG['scene'])


def net_at(mode, k):
    if mode=='cut_m':
        return restore(HIST/'relations/train/cut_m.pt',mode)
    net=JointHGT(**CFG['model'])
    net.load_state_dict(torch.load(DATA/'train'/f'{mode}_{k}.pt',weights_only=True,map_location='cpu'))
    return net.eval()


def read(path):
    return json.loads(path.read_text())


def policy(net,obs,variant='full'):
    g=build(obs,variant)
    pi,v=net([g])
    legal=list(obs.actions())
    active=g.mask.nonzero().flatten()
    actions=[g.actions[i] for i in active.tolist()]
    assert set(actions)==set(legal) and len(legal)==len(actions)
    assert (pi.probs[0,~g.mask]==0).all() and torch.isfinite(v).all()
    p=pi.probs[0,active].double()
    return actions,p/p.sum(),v.item()


def pick(p,u=None):
    if u is None:
        return int(p.argmax())
    return min(int(torch.searchsorted(p.cumsum(0),p.new_tensor(u))),len(p)-1)


def uniforms(case,salt):
    rng=Random(f'ppo-diagnosis/{case}/{salt}')
    return [rng.random() for _ in range(64)]


def replay(case,steps,flows):
    env=Simulator(scene(case))
    assert len(steps)==64
    for t,j,i,k,r,count in steps:
        opts=env.feasible_actions()
        assert t==env.time and len(opts)==count and Action(j,i,k) in opts
        assert env.step((j,i,k))[1]==r
    audit(env)
    assert env.flow_times=={int(j):v for j,v in flows.items()}
    assert -sum(s[4] for s in steps)==sum(env.flow_times.values())
    return env.mean_flow
