"""One complete paired intervention per legal local/edge comparison."""
from copy import deepcopy
from multiprocessing import get_context
from .common import *


@torch.inference_mode()
def collect(job):
    group,s=job
    sc=scene(s)
    net=actor()
    env=Active(sc)
    steps=[]
    branches=[]
    while not env.done:
        x=env.observe()
        a=choose(net,x)
        opts=alternatives(x,a)
        if opts:
            forks=[]
            for act in opts:
                if act==a:
                    forks.append(None)
                else:
                    branch=finish(deepcopy(env),act,net)
                    verify(sc,steps+branch['steps'],branch['orders'])
                    forks.append(branch)
            branches.append(dict(step=len(steps),options=opts,forks=forks))
        _,r,_=env.step(a)
        steps.append([x.time,*a,r])
    orders=outcome(env)
    verify(sc,steps,orders)
    for b in branches:
        ys=[z['orders'] if z else orders for z in b['forks']]
        b['targets']=[targets(ys[0],z,b['options'][0].order) for z in ys[1:]]
    save(OUT/'pairs'/f'{s}.json',dict(case=s,group=group,signature=signature(sc),
                                     steps=steps,orders=orders,branches=branches))
    return s,len(branches),sum(len(b['targets']) for b in branches)


if __name__=='__main__':
    setup()
    assert len(set().union(*(set(cases(g)) for g in ['train','holdout','closed'])))==64
    (OUT/'pairs').mkdir(parents=True,exist_ok=False)
    save(OUT/'pairs/manifest.json',dict(sha=git('rev-parse','HEAD'),cfg=CFG,
                                       actor=digest(WEIGHT),torch=str(torch.__version__)))
    with get_context('fork').Pool(CFG['workers']) as pool:
        for s,n,m in pool.imap_unordered(collect,[(g,s) for g in ('train','holdout') for s in cases(g)]):
            print(s,n,m,flush=True)
