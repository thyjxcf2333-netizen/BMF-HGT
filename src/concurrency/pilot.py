from itertools import product
from multiprocessing import Pool
from statistics import mean
from src.phase44.common import Active, table
from .dispatch import Dispatch
from .scenario import generate, concurrency, OUT, REPORT


def trial(job):
    n, seed, edges, load, method = job
    sc = generate(n, seed, edges, *load)
    sim = Active(sc)
    decide = Dispatch(method)
    counts = []
    while not sim.done:
        obs = sim.observe()
        counts.append(len(obs.orders))
        sim.step(decide(obs))
    sim.check()
    info, _ = concurrency(sc, sim.flow_times)
    return dict(n=n, seed=seed, edges=edges, burst=load[0], interval=load[1],
                pause=load[2], method=method, decision_mean=mean(counts), **info)


if __name__ == '__main__':
    profiles = [(0,5,0),(0,3,0),(45,3.1,55),(48,3.1,56),(50,3.2,60),(52,3.25,70)]
    jobs = product([100], range(510001,510006), [2,4], profiles, ['fcfs','heft'])
    with Pool(12) as workers:
        rows = workers.map(trial, jobs)
    table(OUT/'pilot.csv',rows)
    for profile in profiles:
        sample = [r for r in rows if (r['burst'],r['interval'],r['pause'])==profile]
        print(profile,[(k,round(min(r[k] for r in sample),2),round(mean(r[k] for r in sample),2),
                        round(max(r[k] for r in sample),2)) for k in ('peak','time_mean','decision_mean','in_band')])

def refine():
    profiles = [(54,2.45,39),(56,2.55,42),(56,2.7,48),(52,2.75,45),(54,2.9,48)]
    jobs = product([100], range(510001,510006), [2,4], profiles, ['fcfs','heft'])
    with Pool(14) as workers:
        rows = workers.map(trial, jobs)
    table(OUT/'refine.csv',rows)
    for profile in profiles:
        sample = [r for r in rows if (r['burst'],r['interval'],r['pause'])==profile]
        print(profile,[(k,round(min(r[k] for r in sample),2),round(mean(r[k] for r in sample),2),
                        round(max(r[k] for r in sample),2)) for k in ('peak','time_mean','decision_mean','in_band')])

def sizes():
    profiles = [(52,3,50),(52,3.1,48),(52,3.2,50),(52,3.4,50)]
    jobs = product([100,300,500], range(510001,510006), [2,4], profiles, ['fcfs','heft'])
    with Pool(16) as workers:
        rows = workers.map(trial, jobs)
    table(OUT/'sizes.csv',rows)
    for n,profile in product([100,300,500],profiles):
        sample = [r for r in rows if r['n']==n and (r['burst'],r['interval'],r['pause'])==profile]
        print(n,profile,[(k,round(min(r[k] for r in sample),2),round(mean(r[k] for r in sample),2),
                        round(max(r[k] for r in sample),2)) for k in ('peak','time_mean','decision_mean','in_band')])

def confirm():
    jobs = [(n,s,e,(50,3 if n==100 else 2.85,50),m) for n,s,e,m in
            product([100,300,500],range(510001,510006),[2,4],['fcfs','heft'])]
    with Pool(12) as workers:
        rows = workers.map(trial,jobs)
    table(OUT/'confirm.csv',rows)
    for n in [100,300,500]:
        sample = [r for r in rows if r['n']==n]
        print(n,[(k,round(min(r[k] for r in sample),2),round(mean(r[k] for r in sample),2),
                  round(max(r[k] for r in sample),2)) for k in ('peak','time_mean','decision_mean','in_band')])
