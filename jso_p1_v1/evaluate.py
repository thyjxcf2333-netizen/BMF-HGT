"""Frozen tests only, using the V0 timing convention and independent forked workers."""
from multiprocessing import get_context
from random import Random
from time import perf_counter_ns
import json
import platform
import torch
from jso.ppo import setup
from src.env import Simulator
from src.env.audit import audit
from src.phase44.common import memory
from jso_p1_v0.evaluate import Decide
from .core import CFG,SEED,IDS,OUT,SLOTS,N,restore,encode,scene,signature,batch,check,dump,table,commit,read
from .probe import probe


def policy(mode,seed):
    if mode in CFG['comparison']:
        return Decide(SEED,mode)
    net=restore(mode,seed)
    def choose(obs):
        state,actions=encode(obs,mode)
        i,m=net.decide(batch([state]),greedy=True)[0][0].tolist()
        return actions[i][m]
    return choose


@torch.inference_mode()
def evaluate(job):
    case,seed,mode=job
    warm=policy(mode,seed)
    warm(Simulator(scene(IDS['train'][0])).observe())
    del warm
    select=policy(mode,seed)
    sc=scene(case)
    env=Simulator(sc)
    events=[]
    while not env.done:
        start=perf_counter_ns()
        obs=env.observe()
        a=select(obs)
        ns=perf_counter_ns()-start
        _,r,_=env.step(a)
        events.append((obs.time,a,ns,r))
    rss=memory()
    audit(env)
    assert len(events)==SLOTS and sum(x[3] for x in events)==-sum(env.flow_times.values())
    duration=env.time-min(o.arrival for o in sc.orders)
    row=dict(case=case,seed=seed,method=mode,signature=signature(sc),mean_flow=env.mean_flow,
             throughput=N/duration,online_ms=sum(x[2] for x in events)/SLOTS/1e6,peak_mib=rss)
    dump(OUT/'test'/f'{case}_{seed}_{mode}.json',dict(row=row,flows=env.flow_times,events=events))
    return row


def run():
    setup()
    check()
    accepted=json.loads((OUT/'gate.json').read_text())['accepted']
    seeds=[SEED]+(CFG['extra'] if accepted else [])
    for seed in seeds:
        for m in CFG['methods']:
            restore(m,seed)
    inputs={int(r['case']):r['signature'] for r in read('inputs.csv')}
    jobs=[(c,s,m) for c in IDS['test'] for s in seeds for m in CFG['methods']]
    jobs.extend((c,SEED,m) for c in IDS['test'] for m in CFG['comparison'])
    Random(CFG['test_order_seed']).shuffle(jobs)
    (OUT/'test').mkdir()
    dump(OUT/'evaluation.json',dict(commit=commit(),seeds=seeds,jobs=jobs,system=platform.platform(),
            torch=str(torch.__version__),cpu=next(x.strip() for x in open('/proc/cpuinfo') if x.startswith('model name'))))
    rows=[]
    with get_context('fork').Pool(1,maxtasksperchild=1) as workers:
        for r in workers.imap(evaluate,jobs,chunksize=1):
            assert r['signature']==inputs[r['case']]
            rows.append(r)
            if len(rows)%32==0:
                print(len(rows),'audited episodes',flush=True)
    table(OUT/'test.csv',sorted(rows,key=lambda x:(x['case'],x['seed'],x['method'])))
    probes=[]
    for s in seeds:
        for m in CFG['methods']:
            saved={c:[e[1] for e in json.loads((OUT/'test'/f'{c}_{s}_{m}.json').read_text())['events']]
                   for c in IDS['test']}
            result=probe(restore(m,s),m,s,'test',saved)
            probes.append(result)
            print(result,flush=True)
    table(OUT/'probes.csv',probes)


if __name__=='__main__':
    run()
