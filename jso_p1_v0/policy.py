"""Observable P1 state and bijective encoding of every legal task/location pair."""
from copy import deepcopy
from collections import defaultdict
import torch
from torch import nn
from torch.distributions import Categorical
from jso.model import Policy,encoder,pool,batch
from jso.ppo import Trainer
from jso.dag import P,C,L
from .common import CFG,K,SLOTS,STATIONS,N

TD,LD,ED=14,8,7


def encode(obs):
    orders={o.id:o for o in obs.orders}
    available=defaultdict(dict)
    for a in obs.actions():
        loc=0 if a.node<STATIONS else a.node-STATIONS+1
        available[a[:2]][loc]=a
    keys=sorted(available)
    if not 0<len(keys)<=SLOTS or len(obs.plant.edge)!=K-1 or len(obs.plant.local)!=STATIONS:
        raise ValueError('P1 V0 scene dimensions or terminal state')
    ready={}
    busy=[0]*(STATIONS+K-1)
    pending=[0]*len(busy)
    queue=[0]*len(busy)
    machine=[0]*STATIONS
    waiting=[0]*STATIONS
    active=set()
    agv=travel=0
    for r in obs.tasks:
        if r.done is not None:
            continue
        active.add(r.order)
        st=orders[r.order].station
        running=r.start is not None and r.end is None
        if r.kind=='C':
            if r.assigned is None and r.ready is not None:
                ready[r.order,r.task]=r.ready
                queue[st]+=1
            elif running:
                busy[r.resource]=1
            elif r.assigned is not None and r.start is None:
                pending[r.resource]+=1
        elif r.kind=='M':
            machine[st]+=int(running)
            waiting[st]+=int(r.ready is not None and not running)
        else:
            agv+=int(running)
            travel+=int(r.ready is not None and not running)
    rows=[]
    support=[]
    actions=[]
    for j,i in keys:
        o=orders[j]
        t=o.tasks[i]
        st=o.station
        up,work,down=obs.plant.timing(t,st)
        rows.append([t.work/26,t.upload/18,t.download/4,i/6,st/STATIONS,
                     (obs.time-o.arrival)/50,(obs.time-ready[j,i])/50,len(t.parents)/2,
                     work/13,machine[st],waiting[st]/N,agv/obs.plant.agvs,travel/N,len(available[j,i])/K])
        support.append([k in available[j,i] for k in range(K)])
        actions.append(tuple(available[j,i].get(k) for k in range(K)))
    blank=SLOTS-len(rows)
    mask=torch.arange(SLOTS)<len(rows)
    users=[[i/STATIONS,c.speed/12,busy[i],pending[i]/N,queue[i]/N,machine[i],waiting[i]/N,agv/obs.plant.agvs]
           for i,c in enumerate(obs.plant.local)]
    edges=[[i/K,c.speed/12,c.up_rate/10,c.down_rate/20,c.latency/10,busy[STATIONS+i],pending[STATIONS+i]/N]
           for i,c in enumerate(obs.plant.edge)]
    state=dict(tasks=torch.tensor(rows+[[0.]*TD]*blank,dtype=torch.float32),
               users=torch.tensor(users),servers=torch.tensor(edges),
               tm=mask,um=torch.ones(STATIONS,dtype=torch.bool),sm=torch.ones(K-1,dtype=torch.bool),
               wired=torch.tensor([len(active)/N]),task=mask,
               loc=torch.tensor(support+[[False]*K]*blank,dtype=torch.bool))
    return state,actions


class V0(Policy):
    """Reuse the reproduction's D2RL forward and conditional masked Policy.decide."""
    def __init__(self,plain=False):
        nn.Module.__init__(self)
        self.plain=plain
        self.enc=nn.ModuleList([encoder(d) for d in (TD,LD,ED)])
        d=3*CFG['embedding']+1
        h=CFG['width']
        self.backbone=nn.ModuleList(nn.Linear(d if not i else h+(0 if plain else d),h)
                                    for i in range(CFG['layers']))
        if plain:
            self.flat=nn.Linear(h,SLOTS*K)
        else:
            self.task=nn.Linear(h,SLOTS)
            self.node=nn.Linear(h,K)
        self.value=nn.Linear(h,1)

    def forward(self,s):
        if not self.plain:
            return super().forward(s)
        z=[pool(f(s[key]),s[m]) for f,(key,m) in zip(self.enc,
            [('tasks','tm'),('users','um'),('servers','sm')])]
        h=torch.cat([*z,s['wired']],1)
        for layer in self.backbone:
            h=layer(h).relu()
        return self.flat(h),self.value(h).flatten()

    def decide(self,s,actions=None,greedy=False):
        if not self.plain:
            return super().decide(s,actions,greedy)
        logits,v=self(s)
        mask=s['loc'].flatten(1)
        pi=Categorical(logits=logits.masked_fill(~mask,-torch.inf))
        if actions is None:
            i=pi.logits.argmax(1) if greedy else pi.sample()
        else:
            i=actions[:,0]*K+actions[:,1]
        assert mask[torch.arange(len(i)),i].all()
        return torch.stack((i//K,i%K),1),pi.log_prob(i),v,pi.entropy()


class Agent(Trainer):
    def __init__(self,plain):
        assert (P['epsilon'],P['value_coef'],P['entropy_coef'],C['update_epochs'],L['embedding'])==(
             CFG['clip_or_penalty'],CFG['value_weight'],CFG['entropy_weight'],CFG['epochs'],CFG['embedding'])
        assert not L['normalize_advantage'] and P['batch_size']==SLOTS*CFG['episodes_per_update']
        self.policy=V0(plain)
        self.old=deepcopy(self.policy).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.policy.parameters(),lr=CFG['lr'])

    def update(self,samples):
        if not self.policy.plain:
            return super().update(samples)
        obs,actions,logp,adv,target=zip(*samples)
        obs=batch(obs)
        actions=torch.stack(actions)
        old,a,y=map(torch.tensor,(logp,adv,target))
        logs=[]
        for epoch in range(CFG['epochs']):
            idx=torch.randperm(len(a))
            _,lp,v,entropy=self.policy.decide({k:x[idx] for k,x in obs.items()},actions[idx])
            dr=lp-old[idx]
            ratio=dr.exp()
            if not epoch:
                torch.testing.assert_close(ratio,torch.ones_like(ratio),rtol=1e-5,atol=1e-6)
            eps=CFG['clip_or_penalty']
            pg=torch.minimum(ratio*a[idx],ratio.clamp(1-eps,1+eps)*a[idx]).mean()
            vl=.5*(v-y[idx]).square().mean()
            loss=-pg+CFG['value_weight']*vl-CFG['entropy_weight']*entropy.mean()
            self.optimizer.zero_grad()
            loss.backward()
            grad=nn.utils.clip_grad_norm_(self.policy.parameters(),float('inf'),error_if_nonfinite=True)
            self.optimizer.step()
            logs.append(dict(epoch=epoch+1,loss=loss.item(),grad_norm=grad.item(),value_loss=vl.item(),
                entropy=entropy.mean().item(),kl=(ratio-1-dr).mean().item(),clip_fraction=((ratio-1).abs()>eps).float().mean().item()))
        self.old.load_state_dict(self.policy.state_dict())
        return logs
