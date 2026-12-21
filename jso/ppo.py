"""Collect complete independent episodes and implement equations 24-29."""
from copy import deepcopy
import torch
from .model import Policy,batch,observation
from .dag import C,L,P
from .env import MEC


def setup():
    torch.manual_seed(C['training_seed'])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def gae(rewards,values):
    a=vnext=0.
    rows=[]
    for r,v in reversed(list(zip(rewards,values,strict=True))):
        delta=r+P['gamma']*vnext-v
        a=delta+P['gamma']*P['gae_lambda']*a
        rows.append((a,a+v))
        vnext=v
    return rows[::-1]


def penalty(ratio,adv):
    return adv.abs()*(ratio-1).square()/(2*P['epsilon'])


@torch.no_grad()
def rollout(policy,ins,train,ready=L['ready']):
    env=MEC(ins,ready)
    path=[]
    while not env.done:
        s=observation(env)
        action,lp,v,*_=policy.decide(batch([s]),greedy=not train)
        i,m=action[0].tolist()
        _,r,_,_=env.step(i,m)
        path.append((s,action[0],lp.item(),v.item(),r))
    env.audit()
    targets=gae([p[4] for p in path],[p[3] for p in path])
    return env,[(p[0],p[1],p[2],a,t) for p,(a,t) in zip(path,targets)]


class Trainer:
    def __init__(self):
        self.policy=Policy()
        self.old=deepcopy(self.policy).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.policy.parameters(),lr=P['lr'])

    def update(self,samples):
        obs,acts,old,adv,targets=zip(*samples)
        obs=batch(obs)
        acts=torch.stack(acts)
        old,adv,targets=map(torch.tensor,(old,adv,targets))
        if L['normalize_advantage']:
            adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-8)
        logs=[]
        for epoch in range(C['update_epochs']):
            for idx in torch.randperm(len(acts)).split(P['batch_size']):
                s={k:x[idx] for k,x in obs.items()}
                _,lp,v,entropy,*_=self.policy.decide(s,acts[idx])
                log_ratio=lp-old[idx]
                ratio=log_ratio.exp()
                if not logs:
                    torch.testing.assert_close(ratio,torch.ones_like(ratio),rtol=1e-5,atol=1e-6)
                reg=penalty(ratio,adv[idx])
                pg=(ratio*adv[idx]-reg).mean()
                vl=.5*(v-targets[idx]).square().mean()
                loss=-pg+P['value_coef']*vl-P['entropy_coef']*entropy.mean()
                self.optimizer.zero_grad()
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(self.policy.parameters(),float('inf'),
                                                    error_if_nonfinite=True)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite loss')
                self.optimizer.step()
                with torch.no_grad():
                    logs.append(dict(epoch=epoch+1,steps=len(idx),loss=loss.item(),
                        kl=(ratio-1-log_ratio).mean().item(),entropy=entropy.mean().item(),
                        ratio=ratio.mean().item(),ratio_min=ratio.min().item(),
                        ratio_max=ratio.max().item(),value_loss=vl.item(),
                        penalty=reg.mean().item(),grad_norm=grad.item(),illegal=0))
        self.old.load_state_dict(self.policy.state_dict())
        return logs
