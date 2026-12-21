"""Closed-loop audit, fixed-priority counterfactuals and paired contrasts."""
import json
from statistics import mean
import numpy as np
import torch
from src.env import Action,Simulator
from src.env.audit import audit
from jso.ppo import setup
from jso_p1_v0.train import legal,priority_rate
from .core import CFG,IDS,SEED,OUT,read,table,scene,check,restore,encode,batch,signature,SLOTS,base


@torch.inference_mode()
def fixed(net,m,case,priority):
    env=Simulator(scene(case))
    history=[]
    while not env.done:
        s,options=encode(env.observe(),m)
        t=net(batch([s]))[0][0].masked_fill(~s['task'],-torch.inf)
        row=options[int(t.argmax())]
        a=next(row[i] for i in priority if row[i] is not None)
        history.append(tuple(a))
        env.step(a)
    audit(env)
    return env.mean_flow,history


def run():
    setup()
    check()
    seeds=json.loads((OUT/'evaluation.json').read_text())['seeds']
    assert seeds==[SEED]  # Diagnostic for the failed single seed only.
    saved=read('test.csv')
    assert len(saved)==len(IDS['test'])*7
    initial={r['mode']:r for r in read(f'{SEED}_valid.csv')}
    summary=[]
    curves=[]
    nets={}
    for m in CFG['methods']+CFG['comparison']:
        rows=[r for r in saved if r['method']==m]
        assert sorted(int(r['case']) for r in rows)==IDS['test']
        summary.append(dict(method=m,parameters=initial[m]['parameters'] if m in initial else '',
                  **{k:mean(float(r[k]) for r in rows) for k in ('mean_flow','throughput','online_ms')},
                  peak_mib=max(float(r['peak_mib']) for r in rows)))
        if m in initial:
            nets[m]=restore(m,SEED)
            data=read(f'{SEED}_{m}_validation.csv')
            for k in base.CFG['checkpoints']:
                for label in ('sample','greedy'):
                    group=[r for r in data if int(r['update'])==k and r['mode']==label]
                    counts=[{key:int(v) for key,v in r.items() if key=='multi' or key.startswith('p')} for r in group]
                    p,rate=priority_rate(counts)
                    curves.append(dict(method=m,update=k,decision=label,mean_flow=mean(float(r['flow']) for r in group),
                                       priority=p,match=rate))
    table(OUT/'summary.csv',summary)
    table(OUT/'curves.csv',curves)
    paired=[]
    fixed_rows=[]
    for case in IDS['test']:
        sc=scene(case)
        costs={}
        for name in CFG['methods']+CFG['comparison']:
            log=json.loads((OUT/'test'/f'{case}_{SEED}_{name}.json').read_text())
            env=Simulator(sc)
            assert log['row']['signature']==signature(sc)
            for t,a,dt,r in log['events']:
                obs=env.observe()
                assert t==obs.time and dt>0
                s,options=encode(obs,name)
                legal(s,options,obs)
                _,reward,_=env.step(Action(*a))
                assert r==reward
            audit(env)
            assert len(log['events'])==SLOTS and env.mean_flow==log['row']['mean_flow']
            assert {str(i):x for i,x in env.flow_times.items()}==log['flows']
            costs[name]=env.mean_flow
            if name in nets:
                target=initial[name]['priority']
                rule=tuple(map(int,target[1:]))
                score,trace=fixed(nets[name],name,case,rule)
                exact=int(trace==[tuple(x[1]) for x in log['events']])
                other='p021' if target=='p012' else 'p012'
                alt,_=fixed(nets[name],name,case,tuple(map(int,other[1:])))
                fixed_rows.append(dict(case=case,method=name,priority=target,original=env.mean_flow,
                               identical=exact,fixed_flow=score,alternative=other,alternative_flow=alt))
                if name=='V0':
                    costs['v0_order021']=alt
                if name=='C':
                    costs['c_order012']=alt
        v,a,b,c=[costs[m] for m in CFG['methods']]
        task=(a-v+c-b)/2
        node=(b-v+c-a)/2
        assert task+node==c-v
        paired.append(dict(case=case,**costs,task=task,node=node,interaction=c-b-a+v))
    table(OUT/'fixed_controls.csv',fixed_rows)
    table(OUT/'paired.csv',paired)
    rng=np.random.default_rng(CFG['bootstrap_seed'])
    index=rng.integers(0,len(paired),size=(CFG['bootstrap_draws'],len(paired)))
    contrasts=[]
    for a,b in [('A','V0'),('B','V0'),('C','V0'),('C','A'),('C','B'),('C','fcfs'),('C','heft'),
                ('C','ppo'),('task','zero'),('node','zero'),('interaction','zero'),
                ('v0_order021','V0'),('C','v0_order021'),('C','c_order012')]:
        d=np.array([r[a]-r.get(b,0) for r in paired])
        lo,hi=np.quantile(d[index].mean(1),[.025,.975])
        contrasts.append(dict(left=a,right=b,delta=d.mean(),low=lo,high=hi,wins=int(sum(d<0)),
                         ties=int(sum(d==0)),losses=int(sum(d>0))))
    table(OUT/'contrasts.csv',contrasts)
    print('simulator replays',len(saved),'fixed and alternate controls',len(fixed_rows)*2,
          'fixed matches',sum(r['identical'] for r in fixed_rows))


if __name__=='__main__':
    run()
