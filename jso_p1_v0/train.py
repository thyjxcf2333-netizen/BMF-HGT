"""Matched small-budget training. Test scenarios are never rolled out here."""
import json
import math
import platform
import sys
from statistics import mean
from itertools import permutations
import torch
from jso.ppo import setup
from src.env import Simulator
from src.env.audit import audit
from src.rl import gae
from .policy import encode,batch,Agent,V0
from .common import CFG,K,N,IDS,OUT,SLOTS,table,dump,sha,commit,scene,check

PRIORITIES=list(permutations(range(K)))
CHECKS=CFG['checkpoints']


def legal(state,actions,obs):
    encoded={a for row in actions for a in row if a is not None}
    assert encoded==set(obs.actions()) and len(encoded)==int(state['loc'].sum())
    assert torch.equal(state['loc'].any(1),state['task'])
    assert all((actions[i][j] is not None)==bool(state['loc'][i,j])
               for i in range(len(actions)) for j in range(K))


def priority_stats(steps):
    choices=[(code,m) for code,m in steps if code.bit_count()>=2]
    counts=[sum(next(a for a in p if code&(1<<a))==m for code,m in choices) for p in PRIORITIES]
    return dict(multi=len(choices),**{'p'+''.join(map(str,p)):v for p,v in zip(PRIORITIES,counts)})


def priority_rate(rows):
    nums={k:sum(r[k] for r in rows) for k in rows[0] if k.startswith('p') and k[1:].isdigit()}
    key=max(nums,key=nums.get)
    return key,nums[key]/sum(r['multi'] for r in rows)


def scaled(r):
    return r/(N*CFG['ticks'])


@torch.no_grad()
def collect(net,ids,greedy=False,train=False):
    envs=[Simulator(scene(i)) for i in ids]
    histories=[[] for _ in envs]
    paths=[[] for _ in envs]
    for _ in range(SLOTS):
        obs=[env.observe() for env in envs]
        states,actions=zip(*(encode(o) for o in obs))
        a,lp,v,*_=net.decide(batch(states),greedy=greedy)
        for j,(i,m) in enumerate(a.tolist()):
            legal(states[j],actions[j],obs[j])
            choice=actions[j][i][m]
            _,r,_=envs[j].step(choice)
            code=sum((1<<z) for z,x in enumerate(actions[j][i]) if x is not None)
            histories[j].append((choice,r,code,m))
            if train:
                paths[j].append((states[j],a[j],lp[j].item(),v[j].item(),scaled(r)))
    rows=[]
    samples=[]
    for case,env,path,history in zip(ids,envs,paths,histories):
        audit(env)
        total=sum(r for a,r,c,m in history)
        assert -total==sum(env.flow_times.values())
        assert math.isclose(scaled(total),-env.mean_flow/CFG['ticks'])
        rows.append(dict(case=case,flow=env.mean_flow,reward=scaled(total),
             **priority_stats([(c,m) for a,r,c,m in history]),
             actions='|'.join(f'{a.order}.{a.task}.{a.node}' for a,r,c,m in history),
             rewards='|'.join(str(r) for a,r,c,m in history)))
        if train:
            assert CFG['gamma']==1
            targets=gae([p[4] for p in path],[p[3] for p in path],CFG['lambda'])
            samples.extend((*p[:3],adv,y) for p,(adv,y) in zip(path,targets,strict=True))
    return rows,samples


def validate(net,k):
    rows=[]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CFG['validation_stream'])
        for mode in ('greedy','sample'):
            trajectories,_=collect(net,IDS['validation'],mode=='greedy')
            rows.extend(dict(update=k,mode=mode,**r) for r in trajectories)
            print(k,mode,mean(r['flow'] for r in trajectories),priority_rate(trajectories),flush=True)
    return rows


def assess(val):
    scores={}
    for k in CHECKS:
        for mode in ('greedy','sample'):
            group=[r for r in val if r['mode']==mode and r['update']==k]
            scores[f'{mode}_{k}']=mean(r['flow'] for r in group)
    key,rate=priority_rate([r for r in val if r['update']==CHECKS[-1] and r['mode']=='greedy'])
    improved=all(scores[f'{mode}_{k}']<scores[f'{mode}_0'] for k in CHECKS[-2:] for mode in ('greedy','sample'))
    return dict(scores=scores,priority=key,match=rate,improved=improved,
                accepted=improved and rate<CFG['node_priority_limit'])


def fit(seed,method):
    setup()
    torch.manual_seed(seed)
    agent=Agent(method=='ppo')
    folder=OUT/f'seed{seed}'
    folder.mkdir(exist_ok=True)
    if (folder/f'{method}_0.pt').exists():
        raise FileExistsError('Use a new independent output folder')
    val=[]
    train=[]
    stats=[]
    hashes={}
    for k in range(CHECKS[-1]+1):
        if k:
            b=CFG['episodes_per_update']
            ids=IDS['train'][(k-1)*b:k*b]
            episodes,samples=collect(agent.old,ids,train=True)
            train.extend(dict(update=k,**r) for r in episodes)
            logs=agent.update(samples)
            assert all(math.isfinite(v) for r in logs for v in r.values())
            assert any(r['grad_norm']>0 for r in logs)
            stats.extend(dict(update=k,**r) for r in logs)
        if k in CHECKS:
            val.extend(validate(agent.policy,k))
            path=folder/f'{method}_{k}.pt'
            torch.save(dict(name=method,seed=seed,update=k,model=agent.policy.state_dict(),
                        commit=commit(),config=CFG),path)
            hashes[path.name]=sha(path.read_bytes())
    for name,rows in [('train',train),('validation',val),('updates',stats)]:
        table(folder/f'{method}_{name}.csv',rows)
    summary=assess(val)
    dump(folder/f'{method}_frozen.json',dict(commit=commit(),seed=seed,assessment=summary,
        hashes=hashes,torch=str(torch.__version__),python=platform.python_version()))
    return summary


def restore(seed,method,k=CHECKS[-1]):
    folder=OUT/f'seed{seed}'
    path=folder/f'{method}_{k}.pt'
    meta=json.loads((folder/f'{method}_frozen.json').read_text())
    assert sha(path.read_bytes())==meta['hashes'][path.name]
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert (ck['config'],ck['seed'],ck['update'],ck['name'])==(CFG,seed,k,method)
    net=V0(method=='ppo')
    net.load_state_dict(ck['model'])
    return net.eval()


if __name__=='__main__':
    check()
    assert 'OK' in (OUT/'checks.log').read_text()
    seed=int(sys.argv[1])
    assert seed==CFG['first'] or (seed in CFG['extra'] and json.loads((OUT/'gate.json').read_text())['accepted'])
    decision=fit(seed,'v0')
    if seed==CFG['first']:
        dump(OUT/'gate.json',decision)
    print('V0',decision,flush=True)
    fit(seed,'ppo')
