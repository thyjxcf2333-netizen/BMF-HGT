"""Offline intervention only. Never present private scene information to a policy."""
from dataclasses import asdict
from multiprocessing import Pool
from copy import deepcopy
from math import isclose
from collections import Counter
from statistics import mean
from .common import *
from src.env import synthetic,rollout,Action

P3=BASE.parent/'p3_001'

def run(job):
    spec,seed,ref,net,rec=job
    s=spec['seed']
    sim=Simulator(synthetic(**spec))
    i=int(rec['first_difference'])-1
    for t in range(i):
        a,b=ref['steps'][t],net['steps'][t]
        assert a['pool']==b['pool'] and a['selected']==b['selected']
        sim.step(a['pool'][a['selected']])
    obs=sim.observe()
    acts=[]
    for episode in (ref,net):
        d=episode['steps'][i]
        assert tuple(map(tuple,d['pool']))==pool(obs) and d['time']==obs.time
        acts.append(Action(*d['pool'][d['selected']]))
    assert acts[0]!=acts[1]
    gains=[rollout(obs,a)[0] for a in acts]
    assert isclose(gains[0]-gains[1],float(rec['predicted_gain']),abs_tol=1e-8)
    results={}
    for cont in ('short','top2'):
        for which,a in zip(('rule','learned'),acts):
            env=deepcopy(sim)
            x,_,_=env.step(a)
            while not env.done:
                if cont=='short':
                    decision=shortest(x)
                else:
                    decision=min(pool(x)[:2],key=lambda q:(rollout(x,q)[0],q))
                x,_,_=env.step(decision)
            audit(env)
            times=[r for r in x.tasks if r.done>=obs.time]
            results[cont+'_'+which]=dict(flow=env.mean_flow,
                cpu=sum(r.end-max(obs.time,r.start) for r in times if r.kind=='C' and r.end>obs.time),
                queue=sum(max(0,r.start-max(obs.time,r.uploaded)) for r in times if r.kind=='C'),
                release=sum(r.ready for r in x.tasks if r.kind=='M'),
                logistic=sum(r.ready for r in x.tasks if r.kind=='L'),
                traces=[asdict(r) for r in x.tasks])
    assert isclose(results['top2_rule']['flow'],ref['flow'])
    save(BASE/'443'/f'{seed}_{s}.json',dict(spec=spec,index=i,actions=acts,nominal=gains,paths=results))
    delta=lambda cont,k:results[cont+'_rule'][k]-results[cont+'_learned'][k]
    controlled=delta('top2','flow')
    gain=float(rec['episode_gain'])
    return dict(seed=seed,instance=s,step=i+1,nominal=gains[0]-gains[1],short=delta('short','flow'),
                controlled=controlled,continuation=gain-controlled,episode=gain,
                cpu_saved=delta('top2','cpu'),queue_saved=delta('top2','queue'),
                earlier_M=delta('top2','release'),earlier_L=delta('top2','logistic'))

if __name__=='__main__':
    out=metadata(443,'interventions')
    specs={r['seed']:r for r in json.loads((P3/'data/manifest.json').read_text())['specs']['validation']}
    def episodes(name):
        return {x['seed']:x for x in map(json.loads,(P3/'online'/f'{name}.jsonl').read_text().splitlines())}
    ref=episodes('rule_k2')
    nets={s:episodes(f'l0_{s}_k2') for s in range(301,306)}
    jobs=[]
    for row in csv.DictReader((ROOT/'reports/p3_001/first_difference.csv').open()):
        s,seed=int(row['instance']),int(row['seed'])
        if int(row['first_difference']):
            jobs.append((specs[s],seed,ref[s],nets[seed][s],row))
    assert len(jobs)==129
    with Pool(12) as workers:
        rows=workers.map(run,jobs)
    table(out/'interventions.csv',rows)
    for group in [rows,[r for r in rows if r['nominal']>0],
                  [r for r in rows if r['nominal']>0 and r['episode']<0]]:
        print('n',len(group),'distinct',len(set(r['instance'] for r in group)))
        for k in ('nominal','short','controlled','continuation','episode','cpu_saved','queue_saved','earlier_M','earlier_L'):
            print(k,round(mean(r[k] for r in group),5),Counter((r[k]>1e-8)-(r[k]<-1e-8) for r in group))
