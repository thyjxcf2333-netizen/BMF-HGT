"""Single-seed PPO and Double DQN, reusing P3 masked updates and P1 events."""
from collections import deque
from copy import deepcopy
from statistics import mean
from time import perf_counter
from torch.distributions import Categorical
from src.rl import ppo_update,q_update,transitions
from src.learning.io import save as checkpoint
from .evaluate import load_model
from .network import torch,LEARN,graph,network,Batch
from .common import *

@torch.no_grad()
def sample(net,head,seed,explore,eps,validation,ref):
    cfg=LEARN['rl']
    envs=[Active(scene(cfg['n'],c,'A',seed)) for c in CFG['levels']]
    paths=[[] for _ in envs]
    logs=[[] for _ in envs]
    comparisons=[]
    actual=[]; predicted=[]
    while any(not s.done for s in envs):
        ids=[i for i,s in enumerate(envs) if not s.done]
        obs=[envs[i].observe() for i in ids]
        graphs=[graph(x,pool(x)) for x in obs]
        batch=Batch(graphs,'cpu')
        y=batch(net,head)
        if head is None:
            pi=Categorical(logits=y.policy)
            ix=y.policy.argmax(1) if validation else pi.sample()
            lp=pi.log_prob(ix).tolist()
            if validation:
                initial=batch(ref).score
                comparisons.extend((initial.argmax(1)==ix)[y.mask.sum(1)>1].tolist())
        else:
            ix=y.q.argmax(1)
            lp=[0.]*len(ids)
        for j,i in enumerate(ids):
            g=graphs[j]
            k=int(ix[j])
            if head is not None and not validation and explore.random()<eps:
                k=explore.randrange(len(g.actions))
            assert g.mask[k]
            v=float(y.value[j] if head is None else y.q[j,k])
            _,r,_=envs[i].step(g.actions[k])
            paths[i].append((g,k,r/200,lp[j],v,None))
            logs[i].append([obs[j].time,*g.actions[k],r,lp[j],v])
    means={}
    for i,env in enumerate(envs):
        env.check()
        means[CFG['levels'][i]]=env.mean_flow
        ret=0.
        for _,_,r,_,v,_ in reversed(paths[i]):
            ret+=r
            actual.append(ret)
            predicted.append(v)
        assert abs(ret*200-env.total_reward)<1e-6
    correlation=float(torch.corrcoef(torch.tensor([predicted,actual]))[0,1])
    record=dict(seed=seed,flows=means,flow=mean(means.values()),trajectories=logs,
                return_corr=correlation,mae=mean(abs(x-y) for x,y in zip(actual,predicted)),
                agreement=mean(comparisons) if comparisons else None)
    return paths,record

def train(method):
    assert method in ('ppo','ddqn')
    torch.set_num_threads(1)
    seed=LEARN['seed']
    torch.manual_seed(seed)
    c=LEARN['rl']
    out=metadata(445 if method=='ppo' else 446,method)/method
    out.mkdir(exist_ok=False)
    initial=ref=head=target=frozen=None
    if method=='ppo':
        net,_,initial=load_model('bmf')
        ref=deepcopy(net)
        net.policy.load_state_dict(net.benefit.state_dict())
    else:
        net=network('bmf').eval()
        head=torch.nn.Linear(net.hidden,1)
        target=deepcopy(net).requires_grad_(False)
        frozen=deepcopy(head).requires_grad_(False)
    params=list(net.parameters())+([] if head is None else list(head.parameters()))
    opt=torch.optim.AdamW(params,lr=c['ppo_lr' if head is None else 'dqn_lr'])
    rng,explore=Random(seed),Random(seed+1)
    replay=deque(maxlen=c['replay'])
    updates=steps=0
    curve=[]
    for r in range(0,c['rounds']+1):
        row=dict(round=r)
        if r:
            t=perf_counter()
            eps=max(c['epsilon_floor'],1-(r-1)/(.75*c['rounds']))
            traj,data=sample(net,head,c['start']+r-1,explore,eps,False,None)
            save(out/f'train_{r}.json',data)
            row['sample_s']=perf_counter()-t
            t=perf_counter()
            if head is None:
                stats=ppo_update(traj,net,opt,c,'cpu',rng)
            else:
                replay.extend(transitions(traj))
                stats=q_update(replay,[],net,head,target,frozen,opt,c,'cpu',rng,'ddqn',updates)
                row.update(epsilon=eps,replay=len(replay))
            steps+=sum(map(len,traj))
            updates+=stats['updates']
            row.update(stats,update_s=perf_counter()-t)
        row.update(interactions=steps,total_updates=updates)
        if r in (0,1,4,8):
            _,valid=sample(net,head,LEARN['validation'],explore,0.,True,ref)
            save(out/f'validation_{r}.json',valid)
            valid.pop('trajectories')
            if r==0 and ref is not None:
                assert valid['agreement']==1.
            row.update(validation=valid)
            checkpoint(out/('last.pt' if r==c['rounds'] else f'round_{r}.pt'),dict(
                seed=seed,config=LEARN,method=method,model=net.state_dict(),initial_sha=initial,
                head=head.state_dict() if head else None,optimizer=opt.state_dict(),
                target=target.state_dict() if target else None,target_head=frozen.state_dict() if frozen else None,
                round=r,steps=steps,updates=updates,random=[rng.getstate(),explore.getstate()],rng=torch.get_rng_state()))
        curve.append(row)
        save(out/'curve.json',curve)
        print(json.dumps(row),flush=True)

if __name__=='__main__':
    train(sys.argv[1])
