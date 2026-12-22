"""Head-specific score terms. Critic, entropy, D2RL, optimizer and original rollout stay unchanged."""
import torch
from jso.ppo import penalty
from jso.dag import P,L
from .common import core,BUDGET
from .paired import target


def unpack(net,samples):
    states,acts,lp,ad,y=zip(*samples)
    s=core.batch(states)
    a=torch.stack(acts)
    with torch.no_grad():
        _,old,_,_,_,prob=net.decide(s,a)
        torch.testing.assert_close(old,torch.tensor(lp),atol=2e-6,rtol=1e-5)
    return s,a,torch.tensor(lp),torch.tensor(ad),torch.tensor(y),prob


def terms(lp,pt,pn,a,old_lp,adv,prob,node_adv):
    # Original joint ratio, differentiated along the task path only.
    task_lp=pt.gather(1,a[:,:1]).squeeze(1).log()
    rt=(lp.detach()-old_lp+(task_lp-task_lp.detach())).exp()
    rn=pn/prob.masked_fill(prob==0,1)
    task_gain=rt*adv-penalty(rt,adv)
    node_gain=(prob*(rn*node_adv-penalty(rn,node_adv))).sum(1)
    return task_gain,node_gain,rt,rn


def update(tr,rows,samples,paired,field):
    assert not L['normalize_advantage']
    s,a,lp,adv,y,prob=unpack(tr.old,samples)
    node=target(rows,paired,prob,field)
    logs=[]
    for epoch in range(BUDGET['epochs']):
        i=torch.randperm(len(adv))
        _,new,v,ent,pt,pn=tr.policy.decide({k:x[i] for k,x in s.items()},a[i])
        tg,ng,rt,rn=terms(new,pt,pn,a[i],lp[i],adv[i],prob[i],node[i])
        active=rn[prob[i]>0]
        if not epoch:
            for ratio in (rt,active):
                torch.testing.assert_close(ratio,torch.ones_like(ratio),rtol=1e-5,atol=2e-6)
        vl=.5*(v-y[i]).square().mean()
        loss=-(tg+ng).mean()+P['value_coef']*vl-P['entropy_coef']*ent.mean()
        tr.optimizer.zero_grad()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(tr.policy.parameters(),float('inf'),error_if_nonfinite=True)
        tr.optimizer.step()
        with torch.no_grad():
            logs.append(dict(epoch=epoch+1,steps=len(adv),loss=loss.item(),value_loss=vl.item(),
                       entropy=ent.mean().item(),grad_norm=grad.item(),task_gain=tg.mean().item(),
                       node_gain=ng.mean().item(),ratio_min=rt.min().item(),ratio_max=rt.max().item(),
                       node_min=active.min().item(),node_max=active.max().item(),illegal=0))
    tr.old.load_state_dict(tr.policy.state_dict())
    return logs
