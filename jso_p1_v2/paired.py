"""Offline original P1 states. Random streams depend on case/step, never on chosen role."""
from copy import deepcopy
from multiprocessing import get_context
from random import Random
import torch
from jso_node.credit import draw
from jso_node.experiment import checked_flows
from jso_p1_v0.train import scaled
from src.rl import gae
from src.env import Simulator
from .common import core,scene,CFG,BUDGET,STEPS,IDS


def suffix(env,row,net,value,case,step,stream):
    ids=[(r,m) for r in range(CFG['streams']) for m,a in enumerate(row) if a is not None]
    forks=[deepcopy(env) for _ in ids]
    gens=[Random(f'{stream}/{case}/{step}/{r}') for r in range(CFG['streams'])]
    rewards=[[scaled(e.step(row[m])[1])] for e,(_,m) in zip(forks,ids)]
    values=[[value] for _ in ids]
    for _ in range(step+1,STEPS):
        u=[(g.random(),g.random()) for g in gens]
        states,actions=zip(*(core.encode(e.observe(),'C') for e in forks))
        s=core.batch(states)
        t,p,v=net(s)
        pt=t.masked_fill(~s['task'],-torch.inf).softmax(-1).tolist()
        idx=[draw(q,u[r][0]) for q,(r,m) in zip(pt,ids)]
        a=torch.arange(len(idx))
        pn=p[a,idx].masked_fill(~s['loc'][a,idx],-torch.inf).softmax(-1).tolist()
        for b,(r,m) in enumerate(ids):
            j=draw(pn[b],u[r][1])
            values[b].append(float(v[b]))
            rewards[b].append(scaled(forks[b].step(actions[b][idx[b]][j])[1]))
    for b,(r,m) in enumerate(ids):
        checked_flows(forks[b])
        yield dict(case=case,step=step,stream=r,role=m,node=row[m].node,
                   flow=forks[b].mean_flow,reward=rewards[b][0],mc=sum(rewards[b]),
                   gae=gae(rewards[b],values[b],BUDGET['lambda'])[0][0])


@torch.inference_mode()
def worker(job):
    history,stream=job
    net=_frozen
    case=int(history['case'])
    assert case in IDS['train']
    env=Simulator(scene(case))
    result=[]
    for step,(a,r) in enumerate(zip(history['actions'].split('|'),history['rewards'].split('|'),strict=True)):
        action=tuple(map(int,a.split('.')))
        s,opts=core.encode(env.observe(),'C')
        i=next(i for i,row in enumerate(opts) if action in row)
        if int(s['loc'][i].sum())>1:
            value=float(net(core.batch([s]))[2][0])
            result.extend(suffix(env,opts[i],net,value,case,step,stream))
        _,reward,_=env.step(action)
        assert int(r)==reward
    checked_flows(env)
    assert step+1==STEPS and env.mean_flow==float(history['flow'])
    return result


def init_policy(net):
    global _frozen
    _frozen=net


def simulate(net,rows,stream):
    assert stream in (CFG['train_random'],CFG['audit_random'])
    # These workers never touch the rollout sampler or optimizer RNG.
    with get_context('fork').Pool(CFG['workers'],initializer=init_policy,initargs=(net,)) as pool:
        chunks=pool.map(worker,[(row,stream) for row in rows],chunksize=1)
    return [r for part in chunks for r in part]


def target(rows,branches,prob,field):
    """Zero for singleton masks, expectation centered under the actual old distribution."""
    assert field in ('gae','mc')
    index={int(r['case']):b for b,r in enumerate(rows)}
    sums=torch.zeros_like(prob)
    counts=torch.zeros_like(prob)
    seen=set()
    for r in branches:
        i=index[int(r['case'])]*STEPS+int(r['step'])
        m=int(r['role'])
        key=(i,m,int(r['stream']))
        assert key not in seen and 0<=key[-1]<CFG['streams']
        seen.add(key)
        sums[i,m]+=float(r[field])
        counts[i,m]+=1
    required=(prob>0)&((prob>0).sum(1,keepdim=True)>1)
    assert torch.equal(counts,required.float()*CFG['streams'])
    q=sums.double()/CFG['streams']
    w=prob.double()
    centered=(q-(w*q).sum(1,keepdim=True)/w.sum(1,keepdim=True))*required
    assert (centered*w).sum(1).abs().max()<1e-8
    return centered.float()
