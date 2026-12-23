"""Public input only for B and C. No case generator or episode-private state."""
from bisect import bisect_right
from dataclasses import replace
from heapq import heappush
from random import Random
from src.env import Simulator
from src.phase44.common import CFG as PLANT
from eft_study.base import EFT,visible_work
from .common import CFG,N


def sample(obs,archive,token,draw):
    # Match count at the observed time. If unsupported use nearest counts,
    # moving only the remaining block far enough to start after now.
    n=len(obs.orders)
    if n==N:
        return (),-1,0
    rng=Random(f"{CFG['arrival_rng']}/{token}/{draw}")
    distance={i:abs(bisect_right([o.arrival for o in orders],obs.time)-n) for i,orders in archive.items()}
    d=min(distance.values())
    donor=rng.choice([i for i,g in distance.items() if g==d])
    tail=archive[donor][n:]
    lag=max(0,obs.time+1-tail[0].arrival)
    slots=sorted(set(range(N))-{o.id for o in obs.orders})
    rng.shuffle(slots)
    block=tuple(replace(o,id=j,arrival=o.arrival+lag) for j,o in zip(slots,tail,strict=True))
    return block,donor,d


def perturb(token,draw):
    rng=Random(f"{CFG['service_rng']}/{token}/{draw}")
    j=PLANT['jitter']
    return tuple(tuple(rng.randint(1000-j,1000+j) for _ in range(7)) for _ in range(N))


def branch(obs,extra,noise,first):
    # Attach only this scenario's additional arrivals to a fresh P1 prediction.
    sim=Simulator.predict(obs,tuple(noise[o.id] for o in obs.orders))
    for o in extra:
        assert o.arrival>obs.time and o.id not in sim._orders and o.id not in sim._future
        sim._future[o.id]=o
        sim._scale[o.id]=noise[o.id]
        heappush(sim._events,(o.arrival,'arrival',o.id,-1))
    steps=1
    state,_,done=sim.step(first)
    while not done:
        state,_,done=sim.step(EFT(state))
        steps+=1
    assert -sim.total_reward==sum(sim.flow_times.values())
    return -sim.total_reward,steps


def run(obs,opts,token,count,scenario):
    costs=[]
    sims=[]
    for draw in range(count):
        extra,donor,distance=scenario(draw)
        noise=perturb(token,draw)
        values=[branch(obs,extra,noise,a) for a in opts]
        assert all(h==visible_work(obs)+4*len(extra) for _,h in values)
        costs.append([x for x,_ in values])
        sims.append((donor,distance,values[0][1]))
    return costs,sims


def visible(obs,opts,token,count):
    return run(obs,opts,token,count,lambda draw:((),-1,0))


def historical(obs,opts,token,archive):
    return run(obs,opts,token,CFG['worlds'],lambda draw:sample(obs,archive,token,draw))
