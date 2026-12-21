"""Verify three dispatch rules before policy fitting."""
from dataclasses import asdict
from math import isclose
from statistics import mean
from jso.baselines import rule,play
from jso.env import MEC
from jso.common import table,dump,commit
from jso_audit.replay import calculate
from .data import CFG,OUT,cases

RULES=('Local','Remote','HEFT')


def record(env,h,method):
    gap=env.audit()
    free=[e for e in env.events if not env.jobs[e.task].local]
    lat=env.latency[0]
    energy=env.energy[0]
    norm_t=lat/env.den[0][0]
    norm_e=energy/env.den[0][1]
    cost=env.info()['objective']
    assert isclose(cost,(norm_t+norm_e)/2)
    return dict(h=h,n=len(env.jobs),method=method,cost=cost,ms=1000*lat,energy_j=energy,
                t_ratio=norm_t,e_ratio=norm_e,gap=gap,free=len(free),
                offload=sum(e.node for e in free),all_remote=int(all(e.node for e in free)),
                actions='|'.join(f'{e.task+1}.{e.node}' for e in env.events))


def run_rule(ins,h,name):
    env=MEC(ins)
    act=rule(env,name)
    while not env.done:
        i,m=act(env)
        if name=='Remote':
            assert i==min(env.ready()) and m==int(not ins.tasks[i].local)
        if name=='HEFT':
            assert env.preview(i,m).finish==min(env.preview(i,j).finish for j in env.nodes(i))
        env.step(i,m)
    r=record(env,h,name)
    if name=='Local':
        assert isclose(r['cost'],1) and isclose(r['ms'],sum(t.cycles for t in ins.tasks)/1.2e6)
    check=calculate(ins,[asdict(e) for e in env.events],'base')
    assert isclose(check['application_ms'],r['ms']) and isclose(check['energy_j'],r['energy_j'])
    return r


if __name__=='__main__':
    rows=[]
    for h,ins in cases(10,'validation',CFG['pilot_val_graphs']):
        rows.extend(run_rule(ins,h,m) for m in RULES)
    for m in RULES:
        print(m,*(round(mean(r[k] for r in rows if r['method']==m),6)
                  for k in ('cost','ms','energy_j','all_remote')))
    table(OUT/'baseline_validation.csv',rows)
    assert 'OK' in (OUT/'original_tests.log').read_text()
    dump(OUT/'baseline_pass.json',dict(commit=commit(),episodes=len(rows),legal=True))
