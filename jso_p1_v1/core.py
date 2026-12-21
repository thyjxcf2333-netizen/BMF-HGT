"""Independent 2x2 design. The two factors only replace the specified V0 heads."""
import csv
import json
import os
from pathlib import Path
from copy import deepcopy
from collections import defaultdict
import torch
from torch import nn
from torch.distributions import Categorical
from jso.model import pool,batch
from jso.ppo import Trainer,setup
from jso_p1_v0 import common as base
from jso_p1_v0.common import K,SLOTS,N,STATIONS,scene,signature,commit,table,dump,sha
from jso_p1_v0.policy import V0,Agent as OriginalAgent,encode as original,TD

ROOT=Path(__file__).resolve().parent
OUT=Path(os.getenv('P1V1_OUT',ROOT/'records'))
CFG=json.loads((ROOT/'config.json').read_text())
SEED=CFG['seed']
IDS={k:list(range(CFG[k][0],sum(CFG[k]))) for k in ('train','validation','test')}
PAIR=10


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def prepare():
    base.check()
    assert all(IDS[x]==base.IDS[x] for x in ('train','validation'))
    with (base.OUT/'scenarios.csv').open() as f:
        old={int(x['case']):x['signature'] for x in csv.DictReader(f)}
    excluded=set(old.values())|{signature(scene(i)) for i in (*range(762001,762017),*range(763001,763033))}
    manifest=[]
    for split,ids in IDS.items():
        for case in ids:
            sc=scene(case)
            h=signature(sc)
            if split=='test':
                assert h not in excluded and case not in old
            else:
                assert old[case]==h
            manifest.append(dict(case=case,split=split,signature=h))
    assert len({r['signature'] for r in manifest})==len(manifest)==176
    table(OUT/'inputs.csv',manifest)
    dump(OUT/'lock.json',dict(commit=commit(),config=CFG,v0=base.CFG,
         manifest=sha((OUT/'inputs.csv').read_bytes()),upstream=sha((base.ROOT/'SHA256SUMS').read_bytes())))


def check():
    base.check()
    meta=json.loads((OUT/'lock.json').read_text())
    assert meta['config']==CFG and meta['v0']==base.CFG
    assert meta['manifest']==sha((OUT/'inputs.csv').read_bytes())
    assert meta['upstream']==sha((base.ROOT/'SHA256SUMS').read_bytes())


def encode(obs,mode):
    s,actions=original(obs)
    if mode not in ('B','C'):
        return s,actions
    orders={o.id:o for o in obs.orders}
    pending=defaultdict(int)
    for r in obs.tasks:
        if r.kind=='C' and r.assigned is not None and r.start is None:
            task=orders[r.order].tasks[r.task]
            pending[r.resource]+=obs.plant.timing(task,r.resource)[1]
    cpus=obs.plant.local+obs.plant.edge
    pairs=[]
    for row in actions:
        options=[]
        for a in row:
            if a is None:
                options.append([0.]*PAIR)
                continue
            cpu=cpus[a.node]
            task=orders[a.order].tasks[a.task]
            up,work,down=obs.plant.timing(task,a.node)
            options.append([float(a.node<STATIONS),cpu.speed/12,cpu.setup/10,
                cpu.up_rate/10,cpu.down_rate/20,cpu.latency/10,
                up/3,work/13,down/3,pending[a.node]/30])
        pairs.append(options)
    s['pair']=torch.tensor(pairs+[[[0.]*PAIR]*K]*(SLOTS-len(pairs)),dtype=torch.float32)
    return s,actions


def scorer(dim,h):
    return nn.Sequential(nn.Linear(dim,h),nn.Tanh(),nn.Linear(h,1))


class Model(V0):
    def __init__(self,mode,seed):
        super().__init__()
        assert mode in ('A','B','C')
        self.mode=mode
        dim=base.CFG['width']+base.CFG['embedding']+TD
        # Keep V0's generator position for subsequent rollouts. Each replacement
        # gets identical starting parameters in its single and combined versions.
        with torch.random.fork_rng(devices=[]):
            if mode in ('A','C'):
                torch.manual_seed(seed+101)
                self.task=scorer(dim,CFG['task_hidden'])
            if mode in ('B','C'):
                torch.manual_seed(seed+202)
                self.node=scorer(dim+PAIR,CFG['node_hidden'])

    def forward(self,s):
        z=[layer(s[key]) for layer,key in zip(self.enc,('tasks','users','servers'))]
        glob=torch.cat([pool(t,s[key]) for t,key in zip(z,('tm','um','sm'))]+[s['wired']],1)
        h=glob
        for i,layer in enumerate(self.backbone):
            h=layer(h if i==0 else torch.cat((h,glob),1)).relu()
        # V0 packs eligible tasks into a prefix. Trim only padding.
        n=int(s['task'].sum(1).max())
        x=torch.cat((h[:,None,:].expand(-1,n,-1),z[0][:,:n],s['tasks'][:,:n]),-1)
        t=self.task(x).squeeze(-1) if self.mode in ('A','C') else self.task(h)[:,:n]
        if self.mode in ('B','C'):
            pairs=torch.cat((x[:,:,None,:].expand(-1,-1,K,-1),s['pair'][:,:n]),-1)
            node=self.node(pairs).squeeze(-1)
        else:
            node=self.node(h)[:,None,:].expand(-1,n,-1)
        t=nn.functional.pad(t,(0,SLOTS-n))
        node=nn.functional.pad(node,(0,0,0,SLOTS-n))
        return t,node,self.value(h).flatten()

    def decide(self,s,actions=None,greedy=False):
        t,node,value=self(s)
        n=t.size(1)
        mask=s['task'][:,:n]
        valid=s['loc'][:,:n].clone()
        valid[:,:,0] |= ~mask
        pt=Categorical(logits=t.masked_fill(~mask,-torch.inf))
        pn=Categorical(logits=node.masked_fill(~valid,-torch.inf))
        rid=torch.arange(len(t))
        i=actions[:,0] if actions is not None else (pt.logits.argmax(1) if greedy else pt.sample())
        chosen=Categorical(logits=pn.logits[rid,i])
        j=actions[:,1] if actions is not None else (chosen.logits.argmax(1) if greedy else chosen.sample())
        assert (s['task'][rid,i]&s['loc'][rid,i,j]).all()
        entropy=pt.entropy()+(pt.probs*pn.entropy()).sum(1)
        return torch.stack((i,j),1),pt.log_prob(i)+chosen.log_prob(j),value,entropy,pt.probs,chosen.probs


def make_agent(mode,seed):
    setup()
    torch.manual_seed(seed)
    if mode=='V0':
        return OriginalAgent(False)
    return Adapted(mode,seed)


class Adapted(Trainer):
    def __init__(self,mode,seed):
        self.policy=Model(mode,seed)
        self.old=deepcopy(self.policy).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.policy.parameters(),lr=base.CFG['lr'])


def restore(mode,seed,k=16):
    name=f'{seed}_{mode}_{k}.pt'
    path=OUT/'models'/name
    meta=json.loads((OUT/f'{seed}_{mode}_frozen.json').read_text())
    assert sha(path.read_bytes())==meta['hashes'][name]
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert (ck['mode'],ck['seed'],ck['update'],ck['config'])==(mode,seed,k,CFG)
    net=V0() if mode=='V0' else Model(mode,seed)
    net.load_state_dict(ck['model'])
    return net.eval()


if __name__=='__main__':
    prepare()
    check()
