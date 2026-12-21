"""Shared entity encoders, mask-aware pooling, D2RL, and conditional action support."""
import torch
from torch import nn
from torch.distributions import Categorical
from .dag import P,L

T,U,M=L['task_slots'],L['max_ue'],L['max_es']


def observation(env):
    s=env.observe()
    if len(env.jobs)>T or env.U>U or env.M>M or env.done:
        raise ValueError('outside pilot dimensions or terminal')
    x=torch.zeros(T,5)
    u=torch.zeros(U,2+2*M)
    m=torch.zeros(M,2+2*U)
    loc=torch.zeros(T,M+1,dtype=torch.bool)
    for i,t in enumerate(env.jobs):
        x[i]=torch.tensor([t.cycles/P['task_cycles_range'][1],
            t.bits/(L['kb_bits']*P['task_size_kb_range'][1]),s['depth'][i]/T,
            s['status'][i]/3,s['location'][i]/M])
        loc[i,:len(env.nodes(i))]=True
    for rows,eats,width,n,f in ((u,s['ue_eat'],M,env.M,'local_cycles_per_s'),
                                (m,s['es_eat'],U,env.U,'edge_core_cycles_per_s')):
        for i,eat in enumerate(eats):
            rows[i,0]=P[f]/P['edge_core_cycles_per_s']
            rows[i,1]=eat/L['time_unit_s']
            rows[i,2:2+n]=P['uplink_bps']/1e6/12
            rows[i,2+width:2+width+n]=P['downlink_bps']/1e6/12
    task=torch.zeros(T,dtype=torch.bool)
    task[env.ready()]=True
    return dict(tasks=x,users=u,servers=m,tm=torch.arange(T)<len(env.jobs),
                um=torch.arange(U)<env.U,sm=torch.arange(M)<env.M,
                wired=torch.tensor([P['wired_bps']/25e6]),task=task,loc=loc)


def batch(items):
    return {k:torch.stack([d[k] for d in items]) for k in items[0]}


def encoder(dim):
    h=L['embedding']
    return nn.Sequential(nn.Linear(dim,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU())


def pool(features,mask):
    return features.masked_fill(~mask.unsqueeze(-1),0.).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList([encoder(5),encoder(2+2*M),encoder(2+2*U)])
        d=3*L['embedding']+1
        h=P['hidden_width']
        self.backbone=nn.ModuleList(nn.Linear(d+(h if i else 0),h)
                                    for i in range(P['hidden_layers']))
        self.task=nn.Linear(h,T)
        self.node=nn.Linear(h,M+1)
        self.value=nn.Linear(h,1)

    def forward(self,s):
        e=[pool(module(s[key]),s[mask]) for module,(key,mask) in
           zip(self.enc,[('tasks','tm'),('users','um'),('servers','sm')])]
        base=torch.cat([*e,s['wired']],dim=-1)
        h=base
        for i,layer in enumerate(self.backbone):
            h=layer(torch.cat([h,base],1) if i else base).relu()
        return self.task(h),self.node(h),self.value(h).flatten()

    def decide(self,s,actions=None,greedy=False):
        tasks,places,v=self(s)
        pt=Categorical(logits=tasks.masked_fill(~s['task'],-torch.inf))
        # Only inactive rows get a dummy support. Their task probability is zero.
        support=s['loc'].clone()
        support[:,:,0] |= ~s['tm']
        cond=Categorical(logits=places[:,None,:].expand_as(support).masked_fill(~support,-torch.inf))
        if actions is None:
            a=pt.logits.argmax(1) if greedy else pt.sample()
        else:
            a=actions[:,0]
        idx=torch.arange(len(a))
        pn=Categorical(logits=cond.logits[idx,a])
        if actions is None:
            b=pn.logits.argmax(1) if greedy else pn.sample()
        else:
            b=actions[:,1]
        if not (s['task'][idx,a]&s['loc'][idx,a,b]).all():
            raise ValueError('masked action')
        entropy=pt.entropy()+(pt.probs*cond.entropy()).sum(1)
        return torch.stack((a,b),1),pt.log_prob(a)+pn.log_prob(b),v,entropy,pt.probs,pn.probs
