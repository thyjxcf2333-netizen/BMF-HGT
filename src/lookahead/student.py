"""Offline imitation of pilot full rollouts. No PPO update or additional simulation."""
import torch
from torch import nn
from src.action_value.common import (Action, Active, actor, alternatives, build, digest, git,
                                     read, save, setup, WEIGHT)
from .policy import CFG
from .run import OUT, keys, scenario

HEAD=OUT/'student/head.pt'


@torch.no_grad()
def features(net,x):
    legal=list(x.actions())
    if len(legal)==1:
        return legal[0],[],None
    g=build(x)
    buf=[]
    hook=net.actor.register_forward_pre_hook(lambda module,args:buf.append(args[0].detach()))
    try:
        pi,_=net([g])
    finally:
        hook.remove()
    a=g.actions[int(pi.logits[0].argmax())]
    opts=alternatives(x,a)
    if not opts:
        return a,opts,None
    actions=[b for b,ok in zip(g.actions,g.mask.tolist()) if ok]
    assert len(actions)==len(buf[0]) and set(actions)==set(legal)
    return a,opts,buf[0][[actions.index(b) for b in opts]]


def head(dim):
    width=CFG['student']['hidden']
    return nn.Sequential(nn.Linear(dim,width),nn.Tanh(),nn.Linear(width,1))


class Student:
    def __init__(self,net):
        self.net=net
        data=torch.load(HEAD,map_location='cpu',weights_only=True)
        self.mu,self.sd=data['mu'],data['sd']
        self.model=head(len(self.mu))
        self.model.load_state_dict(data['head'])
        self.model.eval()
        self.hash=digest(HEAD)

    @torch.no_grad()
    def __call__(self,x):
        a,opts,z=features(self.net,x)
        b=opts[int(self.model((z-self.mu)/self.sd).argmax())] if opts else a
        return b,dict(original=a,options=opts)


def train():
    setup()
    torch.manual_seed(CFG['seed'])
    net=actor()
    data=[]
    for key in keys('pilot'):
        env=Active(scenario(key))
        log=read(OUT/'pilot'/f'{key[0]}_{key[1]}.json')['full']
        for step,entry in zip(log['steps'],log['logs'],strict=True):
            a,opts,z=features(net,env.observe())
            b=Action(*step[1:4])
            assert list(a)==entry['original'] and [list(o) for o in opts]==entry['options']
            if opts:
                data.append((z,opts.index(b),a!=b))
            assert env.step(b)[1]==step[4]
        assert env.done
    all_z=torch.cat([r[0] for r in data])
    mu,sd=all_z.mean(0),all_z.std(0).clamp_min(1e-4)
    x=nn.utils.rnn.pad_sequence([(z-mu)/sd for z,_,_ in data],batch_first=True)
    y=torch.tensor([k for _,k,_ in data])
    mask=torch.arange(x.size(1))[None,:]<torch.tensor([len(z) for z,_,_ in data])[:,None]
    cfg=CFG['student']
    model=head(len(mu))
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
    curve=[]
    for epoch in range(cfg['epochs']):
        for idx in torch.randperm(len(y)).split(cfg['batch']):
            logits=model(x[idx]).squeeze(-1).masked_fill(~mask[idx],-torch.inf)
            loss=nn.functional.cross_entropy(logits,y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits=model(x).squeeze(-1).masked_fill(~mask,-torch.inf)
            curve.append(dict(epoch=epoch+1,ce=float(nn.functional.cross_entropy(logits,y)),
                              correct=int((logits.argmax(1)==y).sum())))
    HEAD.parent.mkdir(parents=True,exist_ok=False)
    torch.save(dict(head=model.state_dict(),mu=mu,sd=sd),HEAD)
    meta=dict(commit=git('rev-parse','HEAD'),policy=digest(WEIGHT),head=digest(HEAD),
              seed=CFG['seed'],config=cfg,dim=len(mu),examples=len(y),curve=curve,
              teacher_changes=sum(r[2] for r in data))
    save(HEAD.with_suffix('.json'),meta)
    print(meta)


if __name__=='__main__':
    train()
