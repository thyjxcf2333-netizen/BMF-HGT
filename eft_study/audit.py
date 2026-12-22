"""Post-freeze replay and offline attribution. No policy is fitted here."""
import csv
from itertools import islice
from multiprocessing import get_context
from collections import defaultdict
from statistics import mean
from .base import (CFG,LOADS,OUT,K,N,Simulator,EFT,options,plan,scene,completed,check,signature,
                   read,meta,table,sha,features,trigger)
from .closed import uniforms,decide


def replay(job):
    row,steps=job
    load,case,m,rep=row['load'],int(row['case']),row['method'],int(row['repeat'])
    sc=scene(load,case)
    assert signature(sc)==row['signature']
    env=Simulator(sc)
    draws=uniforms(case,rep) if m=='C' else [0.]*K
    lock=meta('freeze')
    for k,r in enumerate(steps):
        assert all(row[key]==r[key] for key in ['case','load','method','repeat'])
        obs=env.observe()
        a,b,calls,budget,_,scores=decide(obs,m,lock['rule'],lock['rates'][load],draws[k])
        assert int(r['step'])==k and obs.time==int(r['time'])
        assert a==tuple(int(r[x]) for x in ('order','task','eft'))
        assert b.node==int(r['node']) and scores==r['scores']
        assert calls==int(r['branches']) and budget==int(r['steps'])
        assert int(r['ns'])>0 and int(r['ns'])>=int(r['search_ns'])
        assert env.step(b)[1]==int(r['reward'])
    assert checked(row,env,steps)
    return len(steps)


def checked(row,env,steps):
    return (completed(env)==list(map(int,row['flows'].split())) and env.mean_flow==float(row['flow'])
            and len(steps)==K and sum(int(r['steps']) for r in steps)==int(row['steps'])
            and sum(int(r['ns']) for r in steps)/K/1e6==float(row['ms']))


def jobs():
    with (OUT/'trace.csv').open() as f:
        trace=csv.DictReader(f)
        for r in read('episodes'):
            yield r,list(islice(trace,K))
        assert not list(trace)


def offline(job):
    # Only offline: simulate already-visible orders with historical service realizations.
    # Compare nominal / realized visible orders / realized complete trajectory.
    load,case,group=job
    sc=scene(load,case)
    env=Simulator(sc)
    noise={o.id:r for o,r in zip(sc.orders,sc.scale)}
    rows=[]
    for k in range(K):
        obs=env.observe()
        a=EFT(obs)
        opts=options(obs,a)
        if len(opts)>1:
            label,raw=group[k]
            assert int(label['node'])==a.node and a[:2]==(int(label['order']),int(label['stage']))
            p,_,scores=plan(obs,a,opts)
            outcomes={int(r['node']):float(r['flow']) for r in raw}
            assert outcomes[a.node]-min(outcomes.values())==float(label['loss'])
            assert outcomes[a.node]==float(label['flow'])
            visible={}
            for b in opts:
                branch=Simulator.predict(obs,tuple(noise[o.id] for o in obs.orders))
                branch.step(b)
                while not branch.done:
                    branch.step(EFT(branch.observe()))
                visible[b.node]=sum(branch.flow_times.values())
            real_visible=min(visible,key=lambda node:(visible[node],node!=a.node,node))
            if len(obs.orders)==N:
                assert all(outcomes[j]*N==v for j,v in visible.items())
            gain=outcomes[a.node]-outcomes[p.node]
            rows.append(dict(load=load,case=case,step=k,hit=label['hit'],loss=label['loss'],
                        eft=a.node,pred=p.node,real_visible=real_visible,full_best=label['best'],
                        arrived=len(obs.orders),nominal=scores,realized=' '.join(f'{j}:{v}' for j,v in visible.items()),
                        actual=' '.join(f'{j}:{v}' for j,v in outcomes.items()),
                        gain=gain,changed=int(p!=a),positive=int(gain>0),negative=int(gain<0),
                        missed=int(float(label['loss'])>0 and gain<=0),
                        nominal_miss=int(visible[p.node]>min(visible.values())),
                        arrival_miss=int(outcomes[real_visible]>min(outcomes.values()))))
        env.step(a)
    completed(env)
    assert all(float(label['flow'])==env.mean_flow for label,_ in group.values())
    return rows


def inputs():
    labels=defaultdict(dict)
    for r in read('classified'):
        labels[r['load'],int(r['case'])][int(r['step'])]=(r,[])
    for r in read('test_branches'):
        labels[r['load'],int(r['case'])][int(r['step'])][1].append(r)
    return [(l,c,g) for (l,c),g in labels.items()]


def explain(rows):
    summary=[]
    for l in LOADS:
        for tag in ['all','1','0']:
            g=[r for r in rows if r['load']==l and (tag=='all' or tag==r['hit'])]
            summary.append(dict(load=l,hit=tag,n=len(g),failures=sum(float(r['loss'])>0 for r in g),
                   **{k:sum(r[k] for r in g) for k in ('changed','positive','negative','missed','nominal_miss','arrival_miss')},
                   mean_gain=mean(r['gain'] for r in g),loss=mean(float(r['loss']) for r in g)))
    table(OUT/'planner_effect.csv',summary)


if __name__=='__main__':
    check()
    assert sha(OUT/'freeze.json')==meta('evaluation')['freeze']
    with get_context('fork').Pool(CFG['workers']) as pool:
        sizes=list(pool.imap(replay,jobs()))
        print('closed replays and decisions',len(sizes),sum(sizes),flush=True)
        rows=[r for part in pool.imap(offline,inputs()) for r in part]
    print('independent A-state planner audits',len(rows))
    table(OUT/'planner_states.csv',rows)
    explain(rows)
