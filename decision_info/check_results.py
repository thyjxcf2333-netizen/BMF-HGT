"""Independent scoring and replay. Realized futures are used strictly for label verification."""
from collections import defaultdict
from multiprocessing import get_context
import numpy as np
from arrival_cf.predict import branch
from .study import (read,meta,ids,LOADS,scene,Simulator,EFT,N,CFG,completed,
                    options,blocks,predict,Predictor,sha,OUT,digest)
from .analysis import states


def check_offline(item):
    load,i=item
    sc=scene(load,i)
    env=Simulator(sc)
    counts=[0,0]
    for k in range(4*N):
        obs=env.observe()
        a=EFT(obs)
        opts=options(obs,a)
        rest=tuple(o for o in sc.orders if o.arrival>obs.time)
        key=load,i,k
        for j,data in enumerate((OFF,JOINT)):
            if key not in data:
                assert j or len(opts)==1
                continue
            actions=opts if not j else list(obs.actions())
            for b,r in zip(actions,data[key],strict=True):
                assert tuple(int(r[p]) for p in ('order','task','node'))==b
                total,_=branch(obs,rest,sc.scale,b)
                assert total/N==float(r['flow'])
                if not j:
                    assert sum(map(int,r['flows'].split()))==total
                    for m,model in MODELS.items():
                        _,scores=predict(model,obs,a,opts)
                        assert abs(scores[b]-float(r[m]))<1e-10
                else:
                    assert int(r['original'])==(a==b) and int(r['fixed'])==(b[:2]==a[:2])
                counts[j]+=1
        env.step(a)
    completed(env)
    return counts


def check_closed(r):
    m=r['method']
    key=r['load'],int(r['case']),m
    env=Simulator(scene(*key[:2]))
    ticks=0
    for k,x in enumerate(TRACE[key]):
        obs=env.observe()
        a=EFT(obs)
        if m=='EFT':
            b=a
        else:
            b,_=predict(MODELS[m],obs,a,options(obs,a))
        assert tuple(int(x[h]) for h in ('order','task','node'))==b
        assert int(x['time'])==obs.time and int(x['step'])==k
        env.step(b)
        ticks+=int(x['ns'])
    assert completed(env)==list(map(int,r['flows'].split()))
    assert env.mean_flow==float(r['flow']) and ticks/1e6/(4*N)==float(r['ms'])
    return k+1


if __name__=='__main__':
    lock=meta('lock')
    assert digest()==lock['source'] and sha(OUT/'weights.json')==lock['weights']
    OFF=states('offline')
    JOINT=states('joint')
    MODELS={k:Predictor(v) for k,v in meta('weights').items()}
    TRACE=defaultdict(list)
    for r in read('actions'):
        TRACE[r['load'],int(r['case']),r['method']].append(r)
    with get_context('fork').Pool(CFG['workers']) as pool:
        counts=pool.map(check_offline,[(l,i) for l in LOADS for i in ids('offline')])
        totals=np.sum(counts,axis=0)
        assert list(totals)==[len(read(s)) for s in ('offline','joint')]
        print('reconstructed offline and joint totals',*totals)
        steps=pool.map(check_closed,read('closed'))
        assert len(steps)==len(ids('closed'))*len(LOADS)*5 and set(steps)=={4*N}
        print('closed trajectories reproduced',len(steps),'actions',sum(steps))
