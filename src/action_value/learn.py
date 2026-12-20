"""Predict signed edge-minus-local effects from strictly observable state."""
from collections import defaultdict
from torch import nn
from .common import *

MODELS=OUT/'models'


def embeddings(net,x):
    # Reuse the exact P1-HGT encoder with its own layout. Capture its actor input
    # before the first linear layer, without updating or replacing the policy.
    g=build(x)
    buf=[]
    handle=net.actor.register_forward_pre_hook(lambda module,args:buf.append(args[0].detach()))
    try:
        net([g])
    finally:
        handle.remove()
    acts=[a for a,ok in zip(g.actions,g.mask.tolist()) if ok]
    assert len(buf)==1 and len(acts)==len(buf[0])
    return dict(zip(acts,buf[0][:,:2*24].tolist(),strict=True))


def features(x,opts,net):
    tasks={(o.id,i):t for o in x.orders for i,t in enumerate(o.tasks)}
    tr={(r.order,r.task):r for r in x.tasks}
    j,i,local=opts[0]
    job=tasks[j,i]
    order=next(o for o in x.orders if o.id==j)
    own=[job.work,i,x.time-order.arrival,x.time-tr[j,i].ready,
         sum(t.work for h,t in enumerate(order.tasks) if t.kind=='C' and tr[j,h].done is None)]
    legal=list(x.actions())
    z=embeddings(net,x)
    pending=defaultdict(list)
    for r in x.tasks:
        if r.kind=='C' and r.assigned is not None and r.start is None:
            up,length,_=x.plant.timing(tasks[r.order,r.task],r.resource)
            pending[r.resource].append((r.assigned+up-x.time,r.order,r.task,length))
    def load(a):
        up,w,down=x.plant.timing(job,a.node)
        t=0
        for eta,o,h,length in sorted(pending[a.node]):
            if (eta,o,h)<(up,j,i):
                t=max(t,eta)+length
        ahead=max(0,t-up)
        ready=[r for r in legal if r.order!=j and r.node==a.node]
        blocked=sum(sum(b[:2]==r[:2] for b in legal)==1 for r in ready)
        return [len(pending[a.node]),sum(r[3] for r in pending[a.node]),ahead,up+w+down+ahead,
                len(ready),blocked,sum(x.plant.timing(tasks[r[:2]],a.node)[1] for r in ready)]
    shared=[len(x.orders),len(legal),len({r.order for r in legal}),
            sum(o.station==order.station and o.id!=j for o in x.orders)]
    for kind in ('C','M','L'):
        shared.extend([sum(r.kind==kind and r.start is not None and r.end is None for r in x.tasks),
                       sum(r.kind==kind and r.ready is not None and r.start is None for r in x.tasks)])
    out=[]
    for a in opts[1:]:
        base=list(x.plant.timing(job,local))
        edge=list(x.plant.timing(job,a.node))
        diff=sum(edge)-sum(base)
        local_x=own+base+edge+[diff]
        pressure=shared+load(opts[0])+load(a)
        graph=z[opts[0]]+z[a][24:]
        out.append(dict(local=local_x,competition=local_x+pressure,graph=local_x+pressure+graph,
                        nominal=diff,pending=len(pending[a.node])))
    return out


@torch.inference_mode()
def dataset(group):
    net=actor()
    rows=[]
    for case in cases(group):
        env=Active(scene(case))
        d=read(OUT/'pairs'/f'{case}.json')
        assert d['case']==case and d['group']==group and d['signature']==signature(scene(case))
        branches={b['step']:b for b in d['branches']}
        for t,s in enumerate(d['steps']):
            x=env.observe()
            a=choose(net,x)
            assert list(a)==s[1:4] and x.time==s[0]
            opts=alternatives(x,a)
            assert bool(opts)==(t in branches)
            if opts:
                b=branches[t]
                assert b['options']==list(map(list,opts))
                inp=features(x,opts,net)
                for opt,feat,y in zip(opts[1:],inp,b['targets'],strict=True):
                    rows.append(dict(case=case,step=t,order=a.order,task=a.task,node=opt.node,
                                     original=a.node,y=y,**feat))
            assert env.step(a)[1]==s[4]
        env.check()
    return rows


def model(d):
    h=CFG['model']['width']
    return nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),
                         nn.Linear(h,len(CFG['targets'])))


def fit(rows,kind):
    torch.manual_seed(CFG['seed'])
    cfg=CFG['model']
    x=torch.tensor([r[kind] for r in rows],dtype=torch.float)
    y=torch.tensor([r['y'] for r in rows],dtype=torch.float)
    xm,xs=x.mean(0),x.std(0).clamp_min(1e-5)
    ym,ys=y.mean(0),y.std(0).clamp_min(1e-5)
    x,y=(x-xm)/xs,(y-ym)/ys
    net=model(x.size(1))
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    shuffle=torch.Generator().manual_seed(CFG['seed'])
    curve=[]
    for epoch in range(1,cfg['epochs']+1):
        for ids in torch.randperm(len(x),generator=shuffle).split(cfg['batch']):
            loss=(net(x[ids])-y[ids]).square().mean()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            curve.append(dict(method=kind,epoch=epoch,train_mse=float((net(x)-y).square().mean())))
    torch.save(dict(kind=kind,xm=xm,xs=xs,ym=ym,ys=ys,state=net.state_dict(),
                    seed=CFG['seed'],labels=CFG['targets']),MODELS/f'{kind}.pt')
    return curve


def predictor(kind):
    c=torch.load(MODELS/f'{kind}.pt',map_location='cpu',weights_only=True)
    assert c['kind']==kind and c['labels']==CFG['targets']
    net=model(len(c['xm'])).eval()
    net.load_state_dict(c['state'])
    def predict_rows(rows):
        x=torch.tensor([r[kind] for r in rows],dtype=torch.float)
        with torch.inference_mode():
            y=net((x-c['xm'])/c['xs'])*c['ys']+c['ym']
            assert torch.isfinite(y).all()
            return y.tolist()
    return predict_rows


if __name__=='__main__':
    setup()
    MODELS.mkdir(exist_ok=False)
    rows=dataset('train')
    table(MODELS/'curves.csv',[r for kind in CFG['variants'] for r in fit(rows,kind)])
    save(MODELS/'metadata.json',dict(train_cases=list(cases('train')),count=len(rows),
         sha=git('rev-parse','HEAD'),config=CFG,actor=digest(WEIGHT),
         train_mean=[mean(v) for v in zip(*(r['y'] for r in rows))],
         weights={k:digest(MODELS/f'{k}.pt') for k in CFG['variants']}))
    print('Training pairs',len(rows),'inputs',[(m,len(rows[0][m])) for m in CFG['variants']])
