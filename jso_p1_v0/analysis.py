"""Post hoc diagnostics only. Replay all actions against the original simulator."""
import csv
import json
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
import torch
from src.env import Simulator,Action
from src.env.audit import audit
from src.concurrency.dispatch import Dispatch
from src.phase44.common import signature
from jso.ppo import setup
from .common import CFG,IDS,OUT,scene,table,dump,commit,K,STATIONS
from .train import legal,priority_rate,restore,check
from .policy import encode,batch
from .evaluate import METHODS,OneTask


def read(p):
    with (OUT/p).open() as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def run():
    check()
    setup()
    seed=CFG['first']
    manifest={int(r['case']):r['signature'] for r in read('scenarios.csv')}
    models=[restore(seed,'v0',k) for k in CFG['checkpoints']]
    rows=read('test.csv')
    assert len(rows)==len(METHODS)*len(IDS['test'])
    states=[]
    diagnosis=[]
    paired=[]
    metrics=['mean_flow','throughput','online_ms','peak_mib']
    summary=[]
    for m in METHODS:
        items=[r for r in rows if r['method']==m]
        summary.append(dict(method=m,**{k:mean(float(x[k]) for x in items) for k in metrics},
                            max_peak=max(float(x['peak_mib']) for x in items)))
    table(OUT/'summary.csv',summary)
    curves=[]
    for m in ('v0','ppo'):
        validation=read(f'seed{seed}/{m}_validation.csv')
        for mode in ('sample','greedy'):
            for k in CFG['checkpoints']:
                items=[r for r in validation if r['mode']==mode and int(r['update'])==k]
                nums=[{key:int(v) for key,v in r.items() if key=='multi' or key.startswith('p')} for r in items]
                p,rate=priority_rate(nums)
                curves.append(dict(method=m,mode=mode,update=k,flow=mean(float(r['flow']) for r in items),
                                   priority=p,multi=sum(x['multi'] for x in nums),match=rate))
    table(OUT/'curves.csv',curves)
    for case in IDS['test']:
        sc=scene(case)
        assert signature(sc)==manifest[case]
        costs={}
        seqs={}
        for m in METHODS:
            env=Simulator(sc)
            item=json.loads((OUT/'test'/f'{case}_{m}.json').read_text())
            assert item['row']['signature']==manifest[case]
            dispatch=Dispatch('heft')
            seqs[m]=[]
            for step,(t,action,elapsed,r) in enumerate(item['events']):
                a=Action(*action)
                obs=env.observe()
                assert t==obs.time and elapsed>0
                s,choices=encode(obs)
                legal(s,choices,obs)
                i=next(j for j,row in enumerate(choices) if a in row)
                node=choices[i].index(a)
                seqs[m].append(a)
                if m=='v0':
                    states.append(s)
                    available=[j for j,x in enumerate(choices[i]) if x]
                    heft=dispatch(OneTask(obs,a[:2]))
                    order=next(o for o in obs.orders if o.id==a.order)
                    task=order.tasks[a.task]
                    gap=sum(obs.plant.timing(task,a.node))-sum(obs.plant.timing(task,heft.node))
                    diagnosis.append(dict(case=case,step=step,time=t,n_task=len(choices),slot=i,
                        n_node=len(available),mask=''.join(map(str,available)),chosen=node,
                        local_available=int(0 in available),heft_node=choices[i].index(heft),
                        nominal_gap=gap,reward=r))
                _,actual,_=env.step(a)
                assert actual==r
            audit(env)
            assert env.mean_flow==item['row']['mean_flow']
            assert {str(j):v for j,v in env.flow_times.items()}==item['flows']
            costs[m]=env.mean_flow
        v,h,x,y=map(costs.get,('v0','heft','VH','HV'))
        task=((x-h)+(v-y))/2
        node=((y-h)+(v-x))/2
        assert abs(v-h-task-node)<1e-10
        paired.append(dict(case=case,**costs,task=task,node=node,interaction=v-x-y+h,
                 fixed_same=int(seqs['v0']==seqs['Vfixed']),hv_same=int(seqs['HV']==seqs['Hfixed'])))
    table(OUT/'paired.csv',paired)
    diag=[]
    for k,net in zip(CFG['checkpoints'],models):
        inferred=[]
        for start in range(0,len(states),128):
            sb=batch(states[start:start+128])
            t,p,_=net(sb)
            ti=t.masked_fill(~sb['task'],-torch.inf).argmax(1)
            # Hold both state and selected task fixed across model checkpoints.
            ids=torch.tensor([d['slot'] for d in diagnosis[start:start+128]])
            q=p.masked_fill(~sb['loc'][torch.arange(len(ids)),ids],-torch.inf)
            loc=q.argmax(1)
            probs=q.softmax(1)
            inferred.extend(zip(ti.tolist(),loc.tolist(),probs.tolist()))
        mult=[]
        for d,(task,node,probs) in zip(diagnosis,inferred,strict=True):
            if k==CFG['checkpoints'][-1]:
                assert task==d['slot'] and node==d['chosen']
            if d['n_node']>1:
                mult.append((node,probs,d))
            d[f'task{k}']=task
            d[f'node{k}']=node
            d[f'max_prob{k}']=max(probs)
        diag.append(dict(update=k,multi=len(mult),prefer_local=mean(n==0 for n,p,d in mult if d['local_available']),
                  local_prob=mean(p[0] for n,p,d in mult if d['local_available']),
                  node_agreement=mean(n==d['chosen'] for n,p,d in mult),
                  task_agreement=mean(d[f'task{k}']==d['slot'] for d in diagnosis if d['n_task']>1)))
    table(OUT/'fixed_states.csv',diag)
    table(OUT/'decisions.csv',diagnosis)
    rng=np.random.default_rng(CFG['bootstrap_seed'])
    idx=rng.integers(0,len(paired),size=(CFG['bootstrap_repeats'],len(paired)))
    contrasts=[]
    for a,b in [('v0','init'),('v0','fcfs'),('v0','heft'),('v0','ppo'),('v0','VH'),('v0','HV'),
                ('VH','heft'),('HV','heft'),('task','zero'),('node','zero'),('interaction','zero')]:
        d=np.array([r[a]-r.get(b,0.) for r in paired])
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        contrasts.append(dict(a=a,b=b,delta=d.mean(),low=lo,high=hi,wins=int(sum(d<0)),
                              ties=int(sum(d==0)),losses=int(sum(d>0))))
    table(OUT/'contrasts.csv',contrasts)
    same=[r for r in diagnosis if r['n_node']>1]
    diff=[r for r in same if r['chosen']!=r['heft_node']]
    stats=dict(commit=commit(),all_replayed=len(rows),decisions=len(diagnosis),multiple_nodes=len(same),
        multiple_tasks=sum(r['n_task']>1 for r in diagnosis),both=sum(r['n_task']>1 for r in same),
        multi_task_slot=Counter(r['slot'] for r in diagnosis if r['n_task']>1),
        masks=Counter(r['mask'] for r in diagnosis),fixed_same=sum(r['fixed_same'] for r in paired),
        hv_same=sum(r['hv_same'] for r in paired),heft_disagreement=len(diff),
        nominal_gap=mean(r['nominal_gap'] for r in diff) if diff else None,
        positive_gap=sum(r['nominal_gap']>0 for r in diff),
        zero_reward=sum(r['reward']==0 for r in diagnosis),location=Counter(r['chosen'] for r in diagnosis),
        mask_priority_hits=sum(r['chosen']==int(r['mask'][0]) for r in same))
    dump(OUT/'diagnosis.json',stats)
    print(stats)


if __name__=='__main__':
    run()
