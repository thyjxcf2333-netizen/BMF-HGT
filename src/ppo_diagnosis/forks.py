"""Offline interventions. No policy receives a future event, a scale or a result."""
from multiprocessing import get_context
from copy import deepcopy
from .common import *

OUT=DATA/'forks'


def finish(env,a,net,prefix,case,draws=None):
    branch=deepcopy(env)
    steps=[]
    while not branch.done:
        x=branch.observe()
        legal=list(x.actions())
        if steps:
            if len(legal)==1:
                a=legal[0]
            else:
                acts,p,_=policy(net,x)
                u=None if draws is None else draws[len(prefix)+len(steps)]
                a=acts[pick(p,u)]
        _,r,_=branch.step(a)
        steps.append([x.time,*a,r,len(legal)])
    branch.check()
    assert replay(case,prefix+steps,branch.flow_times)==branch.mean_flow
    return dict(flow=branch.mean_flow,flows=branch.flow_times,suffix=steps)


@torch.inference_mode()
def validation(case):
    data=read(DATA/'validation'/f'{case}.json')
    logs={r['k']:r for r in data['logs'] if r['mode']=='joint' and not r['sampled']}
    original,final=logs[0],logs[8]
    init,last=net_at('joint',0),net_at('joint',8)
    trajectory=final['steps']
    env=Active(scene(case))
    previous=original['mean_flow']
    changes=[]
    for t,s in enumerate(trajectory):
        x=env.observe()
        acts,p,_=policy(init,x)
        old=acts[pick(p)]
        new=Action(*s[1:4])
        if new!=old:
            # Hybrid H(t): take t actions of the final policy, use the initial
            # policy thereafter. At a switch we need only compute H(t+1).
            prefix=trajectory[:t]
            changed=finish(env,new,init,prefix,case)
            jobs={o.id:o for o in x.orders}
            def cost(a):
                return sum(x.plant.timing(jobs[a.order].tasks[a.task],a.node))
            _,q,_=policy(last,x)
            assert acts[pick(q)]==new
            row=dict(step=t,time=x.time,old=old,new=new,old_nominal=cost(old),new_nominal=cost(new),
                     before_p=p.tolist(),after_p=q.tolist(),actions=acts,
                     before=previous,delta=changed['flow']-previous,after=changed)
            if not changes:
                assert original['steps'][:t]==prefix and old==Action(*original['steps'][t][1:4])
                row['old_then_final']=finish(env,old,last,prefix,case)
            changes.append(row)
            previous=changed['flow']
        assert env.step(new)[1]==s[4]
    assert previous==final['mean_flow']
    assert sum(r['delta'] for r in changes)==final['mean_flow']-original['mean_flow']
    save(OUT/f'val_{case}.json',dict(case=case,initial=original['mean_flow'],
                                    final=final['mean_flow'],changes=changes))
    return 'val',case,len(changes)


@torch.inference_mode()
def training(idx):
    path=read(DATA/'train/joint_episodes.json')[idx]
    case=path['case']
    k=idx//2
    old,new=net_at('joint',k),net_at('joint',k+1)
    env=Active(scene(case))
    counter=0
    records=[]
    for t,s in enumerate(path['steps']):
        chosen=Action(*s[1:4])
        if s[5]>1:
            if counter%8==0:
                obs=env.observe()
                opts,p,_=policy(old,obs)
                other,q,_=policy(new,obs)
                assert opts==other
                # Same random quantiles after the intervention across all actions.
                outcomes=[[finish(env,a,old,path['steps'][:t],case,
                                  uniforms(case,f'step{t}/draw{draw}')) for a in opts] for draw in range(2)]
                records.append(dict(case=case,step=t,update=k+1,chosen=opts.index(chosen),
                                    opts=opts,p=p.tolist(),q=q.tolist(),outcomes=outcomes))
            counter+=1
        assert env.step(chosen)[1]==s[4]
    env.check()
    save(OUT/f'train_{case}.json',records)
    return 'train',case,len(records)


if __name__=='__main__':
    setup()
    OUT.mkdir(exist_ok=False)
    save(OUT/'metadata.json',dict(commit=git('rev-parse','HEAD')))
    with get_context('fork').Pool(12) as workers:
        for func,keys in [(validation,VALID),(training,range(len(CFG['train_ids'])))]:
            for r in workers.imap_unordered(func,keys):
                print(*r,flush=True)
