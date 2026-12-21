"""One fresh, serial Linux worker per paired test rollout; no changes to P1."""
import csv
import json
import platform
from random import Random
from multiprocessing import get_context
from time import perf_counter_ns
import torch
from jso.ppo import setup
from src.concurrency.dispatch import Dispatch
from src.env import Simulator
from src.env.audit import audit
from src.phase44.common import memory,signature
from .train import restore,check,priority_stats,legal
from .policy import encode,batch
from .common import CFG,IDS,N,SLOTS,OUT,scene,table,dump,commit,STATIONS

METHODS=('fcfs','heft','ppo','v0','VH','HV','Vfixed','init','Hfixed')


class OneTask:
    """Restrict only Dispatch's task set, preserving the observation and upload queues."""
    def __init__(self,obs,key):
        self.orders,self.plant,self.time,self.tasks=obs.orders,obs.plant,obs.time,obs.tasks
        self.obs,self.key=obs,key

    def actions(self):
        return (a for a in self.obs.actions() if a[:2]==self.key)


class Decide:
    def __init__(self,seed,name):
        self.method=name
        self.rule=Dispatch('fcfs' if name=='fcfs' else 'heft')
        if name not in ('heft','fcfs','Hfixed'):
            self.net=restore(seed,'ppo' if name=='ppo' else 'v0',0 if name=='init' else 16)

    def __call__(self,obs):
        method=self.method
        if method in ('fcfs','heft'):
            return self.rule(obs)
        s,choices=encode(obs)
        if method in ('v0','init','ppo'):
            a,b=self.net.decide(batch([s]),greedy=True)[0][0].tolist()
            return choices[a][b]
        if method in ('HV','Hfixed'):
            task=self.rule(obs)[:2]
            i=next(i for i,row in enumerate(choices) if next(x for x in row if x)[:2]==task)
            if method=='Hfixed':
                return next(x for x in choices[i] if x)
            node=self.net(batch([s]))[1][0].masked_fill(~s['loc'][i],-torch.inf).argmax().item()
            return choices[i][node]
        assert method in ('VH','Vfixed')
        i=self.net(batch([s]))[0][0].masked_fill(~s['task'],-torch.inf).argmax().item()
        first=next(x for x in choices[i] if x)
        if method=='Vfixed':
            return first
        return self.rule(OneTask(obs,first[:2]))


@torch.inference_mode()
def evaluate(job):
    seed,case,method=job
    # Warm-up uses a training scenario. New decision object clears ranking cache.
    warm=Decide(seed,method)
    warm(Simulator(scene(IDS['train'][0])).observe())
    del warm
    policy=Decide(seed,method)
    sc=scene(case)
    env=Simulator(sc)
    events=[]
    while not env.done:
        start=perf_counter_ns()
        obs=env.observe()
        a=policy(obs)
        dt=perf_counter_ns()-start
        _,r,_=env.step(a)
        events.append((obs.time,a,dt,r))
    rss=memory()
    audit(env)
    assert len(events)==SLOTS and sum(x[3] for x in events)==-sum(env.flow_times.values())
    duration=max(o.arrival+env.flow_times[o.id] for o in sc.orders)-min(o.arrival for o in sc.orders)
    assert duration==env.time-min(o.arrival for o in sc.orders)
    row=dict(seed=seed,case=case,method=method,signature=signature(sc),mean_flow=env.mean_flow,
             throughput=N/duration,online_ms=sum(x[2] for x in events)/SLOTS/1e6,peak_mib=rss)
    dump(OUT/'test'/f'{case}_{method}.json',dict(row=row,flows=env.flow_times,events=events))
    return row


if __name__=='__main__':
    check()
    assert not json.loads((OUT/'gate.json').read_text())['accepted'], 'This frozen evaluation is for the single-seed diagnostic'
    setup()
    target=OUT/'test'
    target.mkdir()
    jobs=[(CFG['first'],case,m) for case in IDS['test'] for m in METHODS]
    Random(766001).shuffle(jobs)
    dump(OUT/'evaluation.json',dict(commit=commit(),jobs=jobs,cpu=next(line.strip() for line in
         open('/proc/cpuinfo') if line.startswith('model name')),system=platform.platform(),torch=str(torch.__version__)))
    with get_context('fork').Pool(processes=1,maxtasksperchild=1) as workers:
        results=[]
        for row in workers.imap(evaluate,jobs,chunksize=1):
            results.append(row)
            if len(results)%32==0:
                print(len(results),flush=True)
    table(OUT/'test.csv',sorted(results,key=lambda r:(r['case'],r['method'])))
