from multiprocessing import get_context
from time import perf_counter
from src.data.dataset import Sample
from src.train import run_epoch
from src.learning.io import save as checkpoint
from .network import *
from .common import *

def data(split):
    samples=[]
    for path in sorted((BASE/'444'/split).glob('*.json')):
        entry=json.loads(path.read_text())
        sc=scene(*entry['key'])
        assert signature(sc)==entry['sha']
        env=Active(sc)
        labels={v['step']:v for v in entry['labels']}
        for i,a in enumerate(entry['path']):
            if i in labels:
                r=labels[i]
                obs=env.observe()
                opts=pool(obs)
                assert obs.time==r['time'] and tuple(map(tuple,r['actions']))==opts
                g=graph(obs,opts)
                samples.append((Sample(entry['key'][-1],i,g,torch.tensor(r['costs'])),r['remaining']))
            env.step(a)
        env.check()
    return samples

def leaf_input(h):
    # Sum readout retains the absolute scale of a visible backlog.
    return torch.cat([h.sum(0),h.new_tensor([len(h),1.])]).double()

@torch.no_grad()
def fit_leaf(net):
    def features(ds):
        x=[]
        for i in range(0,len(ds),32):
            x.extend(leaf_input(h) for h in net.encode([v.graph for v,_ in ds[i:i+32]]))
        return torch.stack(x),torch.tensor([v for _,v in ds],dtype=torch.double)
    x,y=features(train)
    a,b=features(val)
    weights=torch.linalg.solve(x.T@x+torch.eye(x.size(1),dtype=x.dtype),x.T@y)
    return weights,dict(train_mae=(x@weights-y).abs().mean().item(),
                        val_mae=((a@weights).clamp_min(0)-b).abs().mean().item(),
                        constant_mae=(b-y.mean()).abs().mean().item())

def learn(kind):
    out=BASE/'444'/kind
    out.mkdir(exist_ok=False)
    c=LEARN['supervised']
    seed=LEARN['seed']
    torch.manual_seed(seed)
    model=network(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    rows=[]
    for e in range(1,c['epochs']+1):
        samples=[s for s,_ in train]
        Random(f'{seed}/{e}').shuffle(samples)
        start=perf_counter()
        stats=run_epoch(model,samples,c,'cpu',opt)
        with torch.no_grad(),(out/f'pred_{e}.jsonl').open('w') as f:
            valid=run_epoch(model,[s for s,_ in val],c,'cpu',predictions=f)
        row=dict(epoch=e,train=stats,validation=valid,seconds=perf_counter()-start)
        rows.append(row)
        save(out/'curve.json',rows)
        print(kind,e,stats['regret1'],valid['regret1'],row['seconds'],flush=True)
        checkpoint(out/'last.pt',dict(model=model.state_dict(),config=LEARN,seed=seed,
                   kind=kind,epoch=e,optimizer=opt.state_dict(),rng=torch.get_rng_state()))
    # Fixed final epoch for all four. Only BMF gets the separate planning readout.
    if kind=='bmf':
        weights,diag=fit_leaf(model)
        checkpoint(out/'leaf.pt',dict(weights=weights))
        save(out/'leaf.json',diag)

if __name__=='__main__':
    out=metadata(444,'learning')
    torch.set_num_threads(1)
    train,val=data('train'),data('validation')
    assert len(train)==1152 and len(val)==320
    assert not {s.seed for s,_ in train}&{s.seed for s,_ in val}
    print(torch.__version__,len(train),len(val),flush=True)
    with get_context('fork').Pool(4) as workers:
        workers.map(learn,LEARN['methods'])
