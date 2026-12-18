"""Matched validation, common-state distributions and same-target critic tests."""
from multiprocessing import get_context
from math import log
from .common import *
from src.hgt_ppo.experiment import BASELINES, Dispatch, Decide, run_episode

OUT=DATA/'validation'


def vector(p,actions,obs):
    k=len(p)
    top=p.argsort(descending=True,stable=True)
    entropy=float(-p.dot(p.log()))
    return dict(entropy=entropy,relative_entropy=entropy/log(k) if k>1 else 0.,
                top_p=float(p.max()),gap=float(p[top[0]]-p[top[1]]) if k>1 else 1.,
                edge_p=sum(float(q) for q,a in zip(p,actions) if a.node>=len(obs.plant.local)))


def episode(net,case,mode,k,sampled,cut=None):
    env=Active(scene(case))
    us=uniforms(case,'validation')
    rows,steps=[],[]
    while not env.done:
        obs=env.observe()
        i=len(steps)
        acts,p,v=policy(net,obs,'cut_m' if mode=='cut_m' else 'full')
        index=pick(p,us[i] if sampled else None)
        a=acts[index]
        row=dict(step=i,legal=len(p),v=v,remote=int(a.node>=len(obs.plant.local)),
                 nominal=sum(obs.plant.timing(env._orders[a.order].tasks[a.task],a.node)),
                 **vector(p,acts,obs))
        if cut is not None:
            alt,q,v0=policy(net,obs,'cut_m')
            other,r,v1=policy(cut,obs,'cut_m')
            assert alt==acts==other
            row.update(masked_v=v0,cut_v=v1,masked_kl=float(p.dot(p.log()-q.log())),
                       masked_flip=int(pick(p)!=pick(q)))
        _,reward,_=env.step(a)
        rows.append(row)
        steps.append([obs.time,*a,reward,len(p)])
    env.check()
    assert replay(case,steps,env.flow_times)==env.mean_flow
    total=0
    for row,step in zip(rows[::-1],steps[::-1]):
        total+=step[4]
        row['mc']=total/SCALE
    assert -rows[0]['mc']*UNIT==env.mean_flow or abs(rows[0]['mc']*UNIT+env.mean_flow)<1e-9
    return dict(case=case,mode=mode,k=k,sampled=sampled,mean_flow=env.mean_flow,flows=env.flow_times,
                steps=steps,diagnostics=rows)


def probes(case,steps,models):
    env=Active(scene(case))
    rows=[]
    for i,(t,j,task,node,_,count) in enumerate(steps):
        obs=env.observe()
        if count>1:
            g=build(obs)
            indices=g.mask.nonzero().flatten()
            acts=[g.actions[a] for a in indices.tolist()]
            assert set(acts)==set(obs.actions())
            durations={a:sum(obs.plant.timing(env._orders[a.order].tasks[a.task],a.node)) for a in acts}
            for mode in MODES:
                for k in ROUNDS:
                    pi,_=models[mode,k]([g])
                    p=pi.probs[0,indices].double()
                    p=p/p.sum()
                    if k==0:
                        first=prev=p
                    a=acts[pick(p)]
                    b=acts[pick(first)]
                    c=acts[pick(prev)]
                    rows.append(dict(case=case,step=i,mode=mode,k=k,legal=count,
                            kl0=float(first.dot(first.log()-p.log())),kl_prev=float(prev.dot(prev.log()-p.log())),
                            flip0=int(a!=b),flip_prev=int(a!=c),task_flip=int(a[:2]!=b[:2]),
                            node_flip=int(a.node!=b.node),remote=int(a.node>=len(obs.plant.local)),
                            nominal=durations[a],actions=acts if mode=='joint' and k==0 else None,
                            probs=p.tolist(),**vector(p,acts,obs)))
                    prev=p
        env.step((j,task,node))
    return rows


@torch.inference_mode()
def validate(case):
    models={(m,k):net_at(m,k) for m in MODES for k in ROUNDS}
    cut=net_at('cut_m',8)
    logs=[]
    for m in MODES:
        for k in ROUNDS:
            for sampled in (False,True):
                logs.append(episode(models[m,k],case,m,k,sampled,cut if (m,k)==('joint',8) else None))
    assert logs[0]['steps']==logs[18]['steps'] and logs[1]['steps']==logs[19]['steps']
    for sample in (False,True):
        logs.append(episode(cut,case,'cut_m',8,sample))
    baselines={}
    for m in BASELINES:
        agent=Dispatch(m) if m in ('heft','fcfs') else Decide(m)
        rec,_=run_episode(case,m,agent)
        rec['hash']=getattr(agent,'hash',None)
        assert rec['scenario']==signature(scene(case))
        assert replay(case,rec['steps'],rec['flows'])==rec['mean_flow']
        baselines[m]=rec
    save(OUT/f'{case}.json',dict(signature=signature(scene(case)),baselines=baselines,
                               logs=logs,probes=probes(case,logs[0]['steps'],models)))
    return case


if __name__=='__main__':
    setup()
    OUT.mkdir(exist_ok=False)
    save(OUT/'metadata.json',dict(commit=git('rev-parse','HEAD'),cases=VALID))
    with get_context('fork').Pool(10) as workers:
        for case in workers.imap_unordered(validate,VALID):
            print('verified',case,flush=True)
