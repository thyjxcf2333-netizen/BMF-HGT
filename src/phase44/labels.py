"""Fixed follow-on shortest rule on visible jobs; no reference to future arrivals."""
from .common import *
from multiprocessing import Pool
from time import perf_counter

def collect(job):
    key,split,limit=job
    sc=scene(*key)
    rng=Random(str(key))
    env=Active(sc)
    states=[]
    path=[]
    while not env.done:
        obs=env.observe()
        choices=pool(obs)
        if len(choices)>1:
            states.append((len(path),obs,choices))
        p=rng.random()
        a=choices[0] if p<.5 else choose(obs,choices[:2]) if p<.8 else rng.choice(choices)
        path.append(a)
        env.step(a)
    env.check()
    rows=[]
    for i,obs,choices in rng.sample(states,min(limit,len(states))):
        costs=[cost(obs,a) for a in choices]
        # Absolute remaining flow for a separate value readout with shortest continuation.
        elapsed=sum(obs.time-o.arrival for o in obs.orders)
        remaining=costs[0]*len(obs.orders)-elapsed
        assert remaining>=0
        rows.append(dict(step=i,time=obs.time,actions=choices,costs=costs,remaining=remaining))
    save(BASE/'444'/split/('_'.join(map(str,key))+'.json'),
         dict(key=key,sha=signature(sc),path=path,labels=rows))
    return [split,key,len(rows),sum(len(r['actions']) for r in rows)]

if __name__=='__main__':
    out=metadata(444,'labels')
    cfg=json.loads((ROOT/'configs/phase44/learning.json').read_text())['labels']
    jobs=[((n,c,m,s),split,cfg['per_'+split]) for split in ('train','validation')
          for n,m,s in cfg[split] for c in CFG['levels']]
    start=perf_counter()
    with Pool(12) as workers:
        rows=workers.map(collect,jobs)
    save(out/'label_stats.json',dict(counts=rows,elapsed=perf_counter()-start))
    print(rows)
