"""P2 HGT and matched-width graph controls. Only visible orders enter the graph."""
from dataclasses import replace
from math import sqrt
import torch
from torch import nn
from src.graph import build
from src.models import BMFHGT
from src.models.bmf_hgt import segment_softmax
from src.learning.batch import Batch
from .common import *

LEARN=json.loads((ROOT/'configs/phase44/learning.json').read_text())

def graph(obs,actions):
    # Pool generation always uses the full plant. Coalesce surplus idle replicas
    # in the neural input only. Never merge candidates or occupied resources.
    start=len(obs.plant.local)
    if len(obs.plant.edge)<=CFG['base_edge']:
        return build(obs,actions)
    keep={a.node-start for a in actions if a.node>=start}
    keep.update(r.resource-start for r in obs.tasks if r.kind=='C' and
                r.resource is not None and r.resource>=start)
    seen=set()
    for k,cpu in enumerate(obs.plant.edge):
        if k not in keep and cpu not in seen:
            keep.add(k)
            seen.add(cpu)
    ids={k:i for i,k in enumerate(sorted(keep))}
    plant=replace(obs.plant,edge=tuple(obs.plant.edge[k] for k in ids))
    def reduce_task(t):
        return t if t.edges is None else replace(t,edges=tuple(ids[k] for k in t.edges if k in ids))
    orders=tuple(replace(o,tasks=tuple(map(reduce_task,o.tasks))) for o in obs.orders)
    def remap(k):
        return k if k<start else start+ids[k-start]
    tasks=tuple(replace(r,resource=remap(r.resource)) if r.kind=='C' and r.resource is not None
                else r for r in obs.tasks)
    reduced=replace(obs,plant=plant,orders=orders,tasks=tasks)
    g=build(reduced,[a._replace(node=remap(a.node)) for a in actions])
    assert g.mask.all()
    return replace(g,actions=tuple(actions))

class MeanMessage(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.proj=nn.Linear(d,d)
    def forward(self,l,h,*args,**kwargs):
        features=self.proj(h).index_select(1,l.src)
        count=torch.bincount(l.dst,minlength=h.size(1)).clamp_min(1)
        return torch.zeros_like(h).index_add_(1,l.dst,features)/count[None,:,None]

class RelMessage(nn.Module):
    """One attention head, shared projections, typed additive logits and messages."""
    def __init__(self,d):
        super().__init__()
        self.qkv=nn.Linear(d,3*d)
        self.rel=nn.Embedding(30,d+1)
        self.edge=nn.Linear(8,1)
    def forward(self,l,h,*args,**kwargs):
        q,k,v=self.qkv(h).chunk(3,-1)
        r=self.rel(l.rel)
        logits=(q[:,l.dst]*k[:,l.src]).sum(-1,keepdim=True)/sqrt(h.size(-1))
        weights=segment_softmax(logits+r[:,:1]+self.edge(l.attrs),l.dst,h.size(1))
        return torch.zeros_like(h).index_add_(1,l.dst,(v[:,l.src]+r[:,1:])*weights)

def network(kind):
    assert kind in LEARN['methods']
    kwargs=LEARN['model'].copy()
    if kind!='bmf':
        kwargs.update(propagation=0,direction='none')
    net=BMFHGT(**kwargs)
    if kind in ('gnn','rel'):
        for layer in net.encoder:
            layer.attention=(MeanMessage if kind=='gnn' else RelMessage)(net.hidden)
    return net

def verify():
    out=metadata(444,'structure')
    torch.set_num_threads(1)
    rows=[]
    for n in CFG['orders']:
        env=Active(scene(n,'C4','B',444000))
        x=env.observe()
        for _ in range(40):
            x=env.step(shortest(x))[0]
        opts=pool(x)
        g=graph(x,opts)
        assert g.mask.all() and g.actions==opts
        for kind in LEARN['methods']:
            torch.manual_seed(LEARN['seed'])
            model=network(kind).eval()
            pred=Batch([g],'cpu')(model)
            torch.testing.assert_close(pred.score[0],model(g).scores,atol=2e-5,rtol=1e-4)
            pred.score.sum().backward()
            grads={k:p.grad.norm().item() for k,p in model.named_parameters() if p.grad is not None}
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            assert grads['benefit.weight']>0
            if kind=='bmf':
                for k in ('feedback.0.gate.weight','markers.weight','encoder.0.attention.keys',
                          'encoder.0.attention.mechanism.weight','feedback.1.attention.messages'):
                    assert grads[k]>0,k
                assert all(model.feedback[i].attention.messages.grad[a:b].abs().sum()>0
                           for i in (0,1) for a,b in ((0,15),(15,30)))
            rows.append(dict(n=n,kind=kind,actions=len(opts),nodes=len(g.x),edges=len(g.rel),
                             params=sum(p.numel() for p in model.parameters()),grads=grads))
    save(out/'structure.json',rows)
    print(len(rows),'forward and gradient checks',[(r['kind'],r['params']) for r in rows[:4]])

if __name__=='__main__':
    verify()
