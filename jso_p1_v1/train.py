"""Same full P1 reward, optimizer and rollout order for all 2x2 cells."""
import math
import sys
import json
from statistics import mean
import torch
from src.env import Simulator
from src.env.audit import audit
from src.rl import gae
from jso_p1_v0.train import legal,scaled,priority_stats,priority_rate,collect as original_collect
from .core import (CFG,OUT,base,IDS,SEED,SLOTS,encode,scene,table,sha,commit,
                   check,batch,make_agent,dump,restore)
from .probe import probe


@torch.no_grad()
def collect(net,ids,greedy=False,train=False):
    if getattr(net,'mode','V0') in ('V0','A'):
        return original_collect(net,ids,greedy,train)
    envs=[Simulator(scene(c)) for c in ids]
    histories=[[] for _ in envs]
    paths=[[] for _ in envs]
    for _ in range(SLOTS):
        obs=[env.observe() for env in envs]
        states,actions=zip(*(encode(o,net.mode) for o in obs))
        a,lp,v,*_=net.decide(batch(states),greedy=greedy)
        for b,(i,m) in enumerate(a.tolist()):
            legal(states[b],actions[b],obs[b])
            choice=actions[b][i][m]
            _,r,_=envs[b].step(choice)
            code=sum(1<<z for z,x in enumerate(actions[b][i]) if x is not None)
            histories[b].append((choice,r,code,m))
            if train:
                paths[b].append((states[b],a[b],lp[b].item(),v[b].item(),scaled(r)))
    rows=[]
    samples=[]
    for c,env,path,history in zip(ids,envs,paths,histories):
        audit(env)
        total=sum(r for a,r,code,m in history)
        assert -total==sum(env.flow_times.values()) and math.isclose(scaled(total),-env.mean_flow/base.CFG['ticks'])
        rows.append(dict(case=c,flow=env.mean_flow,reward=scaled(total),
             **priority_stats([(code,m) for a,r,code,m in history]),
             actions='|'.join(f'{a.order}.{a.task}.{a.node}' for a,r,code,m in history),
             rewards='|'.join(str(r) for a,r,code,m in history)))
        if train:
            targets=gae([p[4] for p in path],[p[3] for p in path],base.CFG['lambda'])
            samples.extend((*p[:3],adv,y) for p,(adv,y) in zip(path,targets,strict=True))
    return rows,samples


def fit(mode,seed):
    tr=make_agent(mode,seed)
    stem=f'{seed}_{mode}'
    models=OUT/'models'
    models.mkdir(exist_ok=True)
    assert not (models/f'{stem}_0.pt').exists()
    val,train,updates=[],[],[]
    hashes={}
    for k in range(17):
        if k:
            b=base.CFG['episodes_per_update']
            rows,samples=collect(tr.old,IDS['train'][(k-1)*b:k*b],train=True)
            logs=tr.update(samples)
            assert len(samples)==512 and len(logs)==4 and all(math.isfinite(v) for r in logs for v in r.values())
            assert any(r['grad_norm']>0 for r in logs)
            train.extend(dict(update=k,**r) for r in rows)
            updates.extend(dict(update=k,**r) for r in logs)
        if k in base.CFG['checkpoints']:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(base.CFG['validation_stream'])
                for label in ('greedy','sample'):
                    group,_=collect(tr.policy,IDS['validation'],greedy=label=='greedy')
                    val.extend(dict(update=k,mode=label,**r) for r in group)
                    print(mode,k,label,mean(r['flow'] for r in group),priority_rate(group),flush=True)
            path=models/f'{stem}_{k}.pt'
            torch.save(dict(mode=mode,seed=seed,update=k,config=CFG,commit=commit(),
                            model=tr.policy.state_dict()),path)
            hashes[path.name]=sha(path.read_bytes())
    for key,data in [('train',train),('validation',val),('updates',updates)]:
        p=OUT/f'{stem}_{key}.csv'
        table(p,data)
        if mode=='V0' and seed==SEED:
            assert p.read_bytes()==(base.OUT/f'seed{seed}/v0_{key}.csv').read_bytes()
    num=sum(p.numel() for p in tr.policy.parameters() if p.requires_grad)
    dump(OUT/f'{stem}_frozen.json',dict(commit=commit(),parameters=num,hashes=hashes,torch=str(torch.__version__)))
    if mode=='V0' and seed==SEED:
        from jso_p1_v0.train import restore as legacy
        for k in base.CFG['checkpoints']:
            a,b=restore(mode,seed,k),legacy(seed,'v0',k)
            assert all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters(),strict=True))
    scores={f'{label}_{k}':mean(r['flow'] for r in val if r['mode']==label and r['update']==k)
            for label in ['greedy','sample'] for k in base.CFG['checkpoints']}
    saved={r['case']:[tuple(map(int,x.split('.'))) for x in r['actions'].split('|')]
           for r in val if r['update']==16 and r['mode']=='greedy'}
    report=probe(restore(mode,seed),mode,seed,'validation',saved)
    return dict(**report,**scores,parameters=num)


def assess(r):
    gate=CFG['gate']
    checks={k:r[k]<r[k.split('_')[0]+'_0'] for k in gate['require_improvement']}
    checks.update(task_rotation=r['task_rate']>=gate['minimum_rotation'],
                  node_rotation=r['node_rate']>=gate['minimum_rotation'],
                  not_fixed=r['match']<gate['max_priority_exclusive'])
    return dict(accepted=all(checks.values()),criteria=checks,measured=r,commit=commit())


if __name__=='__main__':
    check()
    assert 'OK' in (OUT/'checks.log').read_text()
    seed=int(sys.argv[1])
    assert seed==SEED or (seed in CFG['extra'] and json.loads((OUT/'gate.json').read_text())['accepted'])
    summary=[fit(m,seed) for m in CFG['methods']]
    table(OUT/f'{seed}_valid.csv',summary)
    if seed==SEED:
        gate=assess(next(x for x in summary if x['mode']==CFG['primary']))
        dump(OUT/'gate.json',gate)
        print(gate)
