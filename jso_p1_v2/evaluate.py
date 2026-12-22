"""Only a trained policy or a visible-state rule in timed online decisions."""
import json
import platform
from collections import Counter
from itertools import combinations
from multiprocessing import get_context
from random import Random
from statistics import mean
from time import perf_counter_ns
import torch
from jso.ppo import setup
from src.phase44.common import memory
from src.env import Simulator,Action
from src.concurrency.dispatch import Dispatch
from jso_p1_v0.evaluate import Decide,OneTask
from jso_p1_v0.train import priority_rate,priority_stats,legal
from jso_p1_v1.probe import logits
from jso_node.experiment import checked_flows
from .common import (CFG,SEED,IDS,OUT,STEPS,load,scene,signature,core,check,read,table,dump,commit)
from .validate import measure


def policy(m):
    if m in ('ppo','fcfs','heft'):
        return Decide(SEED,m)
    net=load('C' if m=='eft' else m)
    eft=Dispatch('fcfs')
    def act(obs):
        state,options=core.encode(obs,'C')
        sb=core.batch([state])
        if m=='eft':
            t=net(sb)[0][0].masked_fill(~state['task'],-torch.inf)
            key=next(a[:2] for a in options[int(t.argmax())] if a is not None)
            return eft(OneTask(obs,key))
        i,j=net.decide(sb,greedy=True)[0][0].tolist()
        return options[i][j]
    return act


@torch.inference_mode()
def run(job):
    case,m=job
    warm=policy(m)
    warm(Simulator(scene(IDS['train'][0])).observe())
    del warm
    f=policy(m)
    sc=scene(case)
    env=Simulator(sc)
    history=[]
    while not env.done:
        t=perf_counter_ns()
        obs=env.observe()
        a=f(obs)
        dt=perf_counter_ns()-t
        _,r,_=env.step(a)
        history.append((obs.time,a,dt,r))
    rss=memory()
    flows=checked_flows(env)
    assert len(history)==STEPS
    record=dict(case=case,method=m,signature=signature(sc),flow=env.mean_flow,
                throughput=core.N/(env.time-min(o.arrival for o in sc.orders)),
                online_ms=mean(x[2] for x in history)/1e6,peak_mib=rss)
    dump(OUT/'test'/f'{case}_{m}.json',dict(record=record,events=history,flows=flows))
    return record


@torch.inference_mode()
def inspect(records):
    nets={m:load(m) for m in CFG['methods']}
    steps=[]
    stats=[]
    for record in records:
        case,m=record['case'],record['method']
        log=json.loads((OUT/'test'/f'{case}_{m}.json').read_text())
        env=Simulator(scene(case))
        actions=[]
        c=Counter()
        for h,(time,action,ns,expected) in enumerate(log['events']):
            obs=env.observe()
            assert time==obs.time and ns>0
            s,options=core.encode(obs,'C')
            legal(s,options,obs)
            a=Action(*action)
            i,j=next((i,j) for i,row in enumerate(options) for j,x in enumerate(row) if x==a)
            mask=s['loc'][i]
            code=sum(1<<z for z in range(3) if mask[z])
            actions.append((code,j))
            if m in nets:
                t,p=logits(nets[m],core.batch([s]))
                assert (int(t[0].argmax()),int(p[0,i].argmax()))==(i,j)
                q=p[0].softmax(-1)
                for u,v in combinations(range(len(options)),2):
                    if int(s['loc'][u].sum())>1 and torch.equal(s['loc'][u],s['loc'][v]):
                        c['pairs']+=1
                        c['switches']+=int(int(q[u].argmax())!=int(q[v].argmax()))
                        c['tv']+=float((q[u]-q[v]).abs().sum())/2
                if int(mask.sum())>1:
                    c['uniform_tv']+=float((q[i]-mask.float()/mask.sum()).abs().sum())/2
                active=sum(r.kind=='C' and r.assigned is not None and r.start is None and
                           r.resource>=core.STATIONS for r in obs.tasks)
                task=next(o for o in obs.orders if o.id==a.order).tasks[a.task]
                steps.append(dict(method=m,case=case,step=h,code=code,role=j,work=task.work,pending=active,
                                  p0=float(q[i,0]),p1=float(q[i,1]),p2=float(q[i,2])))
            _,r,_=env.step(a)
            assert r==expected
        assert checked_flows(env)==log['flows'] and env.mean_flow==record['flow']
        stats.append(dict(method=m,case=case,**priority_stats(actions),
                          **{k:c[k] for k in ('pairs','switches','tv','uniform_tv')}))
    table(OUT/'steps.csv',steps)
    table(OUT/'probe.csv',stats)
    summary=[]
    for m in CFG['methods']+CFG['references']:
        rows=[r for r in stats if r['method']==m]
        p,match=priority_rate(rows)
        def total(key):
            return sum(x[key] for x in rows)
        summary.append(dict(method=m,priority=p,match=match,multi=total('multi'),hits=total(p),
                     pairs=total('pairs'),switches=total('switches'),tv=total('tv')/max(1,total('pairs')) if m in nets else '',
                     uniform_tv=total('uniform_tv')/total('multi') if m in nets else ''))
    table(OUT/'behavior.csv',summary)


if __name__=='__main__':
    setup()
    check()
    assert set(json.loads((OUT/'gate.json').read_text())['results'])=={'A','B'}
    (OUT/'test').mkdir()
    jobs=[(c,m) for c in IDS['test'] for m in CFG['methods']+CFG['references']]
    Random(CFG['test_order']).shuffle(jobs)
    dump(OUT/'evaluation.json',dict(commit=commit(),jobs=jobs,platform=platform.platform(),
             cpu=next(x.strip() for x in open('/proc/cpuinfo') if x.startswith('model name'))))
    manifest={int(r['case']):r['signature'] for r in read('inputs')}
    with get_context('fork').Pool(1,maxtasksperchild=1) as pool:
        results=[]
        for r in pool.imap(run,jobs):
            assert r['signature']==manifest[r['case']]
            results.append(r)
            if len(results)%32==0:
                print(len(results),'test episodes',flush=True)
    table(OUT/'test.csv',results)
    inspect(results)
    data=[]
    for m in CFG['methods']:
        reference={r['case']:r['flow'] for r in results if r['method']==m}
        for row in measure(load(m),IDS['test'],CFG['test_random']):
            if row['decision']=='greedy':
                assert row['flow']==reference[row['case']]
            data.append(dict(method=m,**row))
    table(OUT/'sampling.csv',data)
    print('completed all audits')
