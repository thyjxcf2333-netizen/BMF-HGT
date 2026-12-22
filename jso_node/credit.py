"""Estimate node contrasts on archived training states. Never update a parameter."""
from copy import deepcopy
from random import Random
import json
import torch
from jso.common import dump,commit
from jso.ppo import setup
from jso_p1_v0.train import scaled
from src.rl import gae
from .experiment import (check,core,CFG,SEED,K,OUT,Simulator,network,save_jobs,
                         checked_flows,logits,legal)

LAM = core.base.CFG['lambda']
TICKS = core.base.CFG['ticks']


def draw(prob, u):
    mass = 0.
    last = None
    for i,p in enumerate(prob):
        if p>0:
            last = i
            mass += p
            if u<mass:
                return i
    assert abs(mass-1)<1e-5
    return last


def sampled_suffix(env, options, net, v, case, step):
    # Common uniforms indexed by remaining decision, separately for task and node.
    ids = [(r,m) for r in range(CFG['streams']) for m,a in enumerate(options) if a is not None]
    forks = [deepcopy(env) for _ in ids]
    rngs = [Random(f"{CFG['stream_seed']}/{case}/{step}/{r}") for r in range(CFG['streams'])]
    rewards = [[scaled(e.step(options[m])[1])] for e,(_,m) in zip(forks,ids)]
    values = [[v] for _ in ids]
    for _ in range(step+1,K):
        streams = [(g.random(),g.random()) for g in rngs]
        s,actions = zip(*(core.encode(e.observe(),'C') for e in forks))
        sb = core.batch(s)
        t,p,vs = net(sb)
        pts = t.masked_fill(~sb['task'],-torch.inf).softmax(-1).tolist()
        rows = [draw(q,streams[r][0]) for q,(r,m) in zip(pts,ids)]
        index = torch.arange(len(ids))
        pns = p[index,rows].masked_fill(~sb['loc'][index,rows],-torch.inf).softmax(-1).tolist()
        for b,(r,m) in enumerate(ids):
            j = draw(pns[b],streams[r][1])
            a = actions[b][rows[b]][j]
            values[b].append(float(vs[b]))
            rewards[b].append(scaled(forks[b].step(a)[1]))
    for b,(r,m) in enumerate(ids):
        f = checked_flows(forks[b])
        yield dict(stream=r,role=m,flow=forks[b].mean_flow,own=f[options[m].order],
                   immediate=rewards[b][0]*TICKS,mc=sum(rewards[b])*TICKS,
                   advantage=gae(rewards[b],values[b],LAM)[0][0]*TICKS)


@torch.inference_mode()
def credit(record):
    case = int(record['case'])
    k = int(record['update'])-1
    net = network(k)
    zero = network(0)
    last = network(CFG['checkpoint'])
    env = Simulator(core.scene(case))
    observed, branches, values, rewards = [],[],[],[]
    for step,(act,actual) in enumerate(zip(record['actions'].split('|'),record['rewards'].split('|'),strict=True)):
        obs = env.observe()
        s,options = core.encode(obs,'C')
        legal(s,options,obs)
        a = tuple(map(int,act.split('.')))
        i,j = next((i,j) for i,row in enumerate(options) for j,x in enumerate(row) if x==a)
        sb = core.batch([s])
        _,p,v = net(sb)
        values.append(float(v[0]))
        probs = p[0,i].masked_fill(~s['loc'][i],-torch.inf).softmax(0)
        key = dict(case=case,checkpoint=k,step=step)
        if int(s['loc'][i].sum())>1:
            first = logits(zero,sb)[1][0,i].softmax(0)
            final = logits(last,sb)[1][0,i].softmax(0)
            for r in sampled_suffix(env,options[i],net,values[-1],case,step):
                m = r['role']
                branches.append(dict(**key,**r,prob=float(probs[m]),p_init=float(first[m]),p_final=float(final[m])))
        _,reward,_ = env.step(a)
        assert reward==int(actual)
        rewards.append(scaled(reward))
        observed.append(dict(**key,action=act,role=j,choices=int(s['loc'][i].sum()),value=values[-1]*TICKS,
                             reward=rewards[-1]*TICKS))
    checked_flows(env)
    assert len(observed)==K and env.mean_flow==float(record['flow'])
    for i,(adv,_) in enumerate(gae(rewards,values,LAM)):
        observed[i].update(advantage=adv*TICKS,mc=sum(rewards[i:])*TICKS)
    return observed,branches


if __name__=='__main__':
    setup()
    check()
    assert json.loads((OUT/'run.json').read_text())['config']==CFG
    data = [r for r in core.read(f'{SEED}_C_train.csv') if int(r['update'])-1 in CFG['training_snapshots']]
    assert len(data)==32 and len({r['case'] for r in data})==32
    assert not (OUT/'replay.json').exists()
    dump(OUT/'replay.json',dict(commit=commit(),cases=[int(r['case']) for r in data],
                                 unit='flow ticks, raw PPO targets multiplied by 50'))
    save_jobs(credit,data,['historical','sampled'])
