"""Fork actual P1 states for offline interventions. No training or state prediction."""
from copy import deepcopy
from dataclasses import replace
from itertools import permutations
from multiprocessing import get_context
from pathlib import Path
import json
import os
import platform
import torch
from jso.ppo import setup
from jso.common import table, dump, commit, sha
from jso_p1_v0.evaluate import OneTask
from jso_p1_v0.train import legal
from jso_p1_v1 import core
from jso_p1_v1.probe import logits
from src.concurrency.dispatch import Dispatch
from src.concurrency.scenario import generate
from src.env import Simulator
from src.env.audit import audit

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'config.json').read_text())
OUT = Path(os.getenv('NODE_OUT', ROOT/'records'))
N, SEED = CFG['orders'], CFG['training_seed']
K = 4*N
CASES = range(CFG['case_start'], CFG['case_start']+CFG['cases'])
ORDERS = [''.join(p) for p in permutations('012')]
RULE = Dispatch('fcfs')


def scene(load, case):
    return generate(N, case, CFG['edges'], **CFG['loads'][load])


def network(k):
    return core.restore(CFG['network'], SEED, k)


def check():
    core.check()
    assert SEED == core.SEED and N == core.N and CFG['network'] == 'C'
    for folder in ('jso_p1_v0','jso_p1_v1'):
        for line in (ROOT.parent/folder/'SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ', 1)
            assert digest == sha((ROOT.parent/name).read_bytes()), name


def manifest():
    old = {r['signature'] for r in core.read('inputs.csv')}
    old.update(core.signature(core.scene(i)) for i in core.base.IDS['test'])
    data = []
    for case in CASES:
        ref = core.scene(case)
        assert ref == scene('reference', case)
        for load in CFG['loads']:
            sc = scene(load, case)
            assert sc.plant == ref.plant and sc.scale == ref.scale
            assert tuple(replace(o, arrival=r.arrival) for o,r in zip(sc.orders, ref.orders)) == ref.orders
            h = core.signature(sc)
            assert h not in old
            old.add(h)
            data.append(dict(case=case,load=load,signature=h,arrivals=' '.join(str(o.arrival) for o in sc.orders)))
    table(OUT/'inputs.csv',data)


def decide(obs, net, rule='C'):
    s, options = core.encode(obs,'C')
    t, p = logits(net,core.batch([s]))
    i = int(t[0].argmax())
    row = options[i]
    proba = p[0,i].softmax(0).tolist()
    if rule == 'C':
        j = int(p[0,i].argmax())
    elif rule == 'eft':
        key = next(a[:2] for a in row if a is not None)
        j = row.index(RULE(OneTask(obs,key)))
    else:
        j = next(int(v) for v in rule if row[int(v)] is not None)
    return row, j, proba


def checked_flows(env):
    audit(env)
    f = env.flow_times
    assert len(f)==N and -env.total_reward==sum(f.values())
    return [f[i] for i in range(N)]


def continuation(env, first, rule, net):
    fork = deepcopy(env)
    fork.step(first)
    while not fork.done:
        row,j,_ = decide(fork.observe(), net, rule)
        fork.step(row[j])
    return checked_flows(fork)


def features(obs, a):
    task = next(o for o in obs.orders if o.id==a.order).tasks[a.task]
    states = [r for r in obs.tasks if r.done is None]
    edge = [r for r in states if r.kind=='C' and r.assigned is not None and r.resource>=core.STATIONS]
    return dict(time=obs.time, order=a.order, task=a.task, work=task.work,
                active=len({r.order for r in states}),
                ready=sum(r.kind=='C' and r.ready is not None and r.assigned is None for r in states),
                busy=sum(r.start is not None and r.end is None for r in edge),
                pending=sum(r.start is None for r in edge))


@torch.inference_mode()
def run(job):
    load, case = job
    sc = scene(load, case)
    net = network(CFG['checkpoint'])
    closed, states, branches = [], [], []
    for rule in ['C',*ORDERS,'eft']:
        env = Simulator(sc)
        history = []
        for step in range(K):
            obs = env.observe()
            row, j, prob = decide(obs,net,rule)
            a = row[j]
            history.append('.'.join(map(str,a)))
            if rule=='C':
                legal(*core.encode(obs,'C'),obs)
                roles = [m for m,x in enumerate(row) if x is not None]
                key = dict(load=load,case=case,step=step)
                states.append(dict(**key,**features(obs,a),mask=''.join(map(str,roles)),chosen=j,
                                   eft=decide(obs,net,'eft')[1],p0=prob[0],p1=prob[1],p2=prob[2]))
                if len(roles)>1:
                    for suffix in ('C','eft'):
                        for m in roles:
                            flows = continuation(env,row[m],suffix,net)
                            branches.append(dict(**key,suffix=suffix,role=m,node=row[m].node,
                                flow=sum(flows)/N,own=flows[a.order],others=sum(flows)-flows[a.order],
                                flows=' '.join(map(str,flows))))
                    assert obs==env.observe()
            env.step(a)
        f = checked_flows(env)
        if rule=='C':
            for r in branches:
                if r['suffix']=='C' and states[r['step']]['chosen']==r['role']:
                    assert r['flows']==' '.join(map(str,f))
        span = env.time-min(o.arrival for o in sc.orders)
        closed.append(dict(load=load,case=case,rule=rule,flow=env.mean_flow,
                           active_time=sum(f)/span,peak=max(sum(o.arrival<=t<o.arrival+f[o.id]
                           for o in sc.orders) for t in {o.arrival for o in sc.orders}),
                           flows=' '.join(map(str,f)),actions='|'.join(history)))
    return closed, states, branches


def save_jobs(fn,jobs,names):
    dest = [OUT/(name+'.csv') for name in names]
    assert not any(p.exists() for p in dest)
    groups = [[] for _ in names]
    with get_context('fork').Pool(CFG['workers']) as pool:
        for i, result in enumerate(pool.imap(fn,jobs),1):
            for group,rows in zip(groups,result,strict=True):
                group.extend(rows)
            if i%8==0:
                print(i,'/',len(jobs),[len(g) for g in groups],flush=True)
    for p,rows in zip(dest,groups):
        table(p,rows)


if __name__=='__main__':
    setup()
    check()
    assert not (OUT/'run.json').exists()
    manifest()
    dump(OUT/'run.json',dict(commit=commit(),config=CFG,python=platform.python_version(),torch=str(torch.__version__),
                             model_manifest=json.loads((core.OUT/f'{SEED}_C_frozen.json').read_text())))
    save_jobs(run,[(load,case) for load in CFG['loads'] for case in CASES],['episodes','states','branches'])
