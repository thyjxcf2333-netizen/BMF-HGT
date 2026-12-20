"""Paired comparisons on complete production episodes, never individual actions."""
from collections import Counter
from csv import DictReader
from statistics import mean
from dataclasses import replace
import numpy as np
from src.action_value.common import read, table, save, git, digest, WEIGHT
from src.phase44.common import BASE
from .run import OUT, keys, scenario, verify
from .policy import CFG
from .student import HEAD


def compare(scene,by_method):
    allrows=[]
    n=len(by_method['full'])
    ix=np.random.default_rng(CFG['seed']).integers(0,n,(CFG['bootstrap'],n))
    for m,rows in by_method.items():
        flow=np.array([r['flow'] for r in rows])
        ms=mean(r['ms'] for r in rows)
        sims=mean(r['simulations'] for r in rows)
        for baseline,base in by_method.items():
            if m==baseline:
                continue
            ref=np.array([r['flow'] for r in base])
            delta=flow-ref
            lo,hi=np.quantile(delta[ix].mean(axis=1),[.025,.975])
            k=mean(r['simulations'] for r in base)
            allrows.append(dict(scene=scene,method=m,baseline=baseline,n=n,
                flow=flow.mean(),ms=ms,simulations=sims,delta=delta.mean(),
                lower=lo,upper=hi,win=int(sum(delta<0)),tie=int(sum(delta==0)),
                loss=int(sum(delta>0)),gain_pct=-100*delta.mean()/ref.mean(),
                time_saved_pct=100*(1-ms/mean(r['ms'] for r in base)),
                sims_saved_pct=100*(1-sims/k) if k else ''))
    return allrows


def analyze():
    bmf=digest(BASE/'444/bmf/last.pt')
    nstep=0
    counts=Counter()
    paired=[]
    methods=CFG['baselines']+list(CFG['plans'])+['student','immediate']
    for scene in CFG['scenes']:
        rows={m:[] for m in methods}
        for key in keys('main'):
            if key[0]!=scene:
                continue
            sc=scenario(key)
            if scene=='burst':
                other=scenario(('stream',key[1]))
                assert sc.scale==other.scale and sc.plant==other.plant
                assert [replace(o,arrival=t.arrival) for o,t in zip(sc.orders,other.orders)]==list(other.orders)
            file=f'{scene}_{key[1]}.json'
            logs=read(OUT/'main'/file)
            logs['immediate']=read(OUT/'serial'/file)['immediate']
            assert logs['bmf2']['model']==bmf
            assert logs['student']['model']==digest(HEAD)
            assert set(logs)==set(methods)
            assert len({z['row']['signature'] for z in logs.values()})==1
            for m,log in logs.items():
                r=log['row']
                rows[m].append(r)
                assert verify(sc,log['steps'],log['flows'])==r['flow']
                assert len(log['steps'])==len(log['logs'])==r['decisions']
                nstep+=len(log['steps'])
                for s,z in zip(log['steps'],log['logs'],strict=True):
                    if 'original' in z:
                        assert s[1:3]==z['original'][:2]
                    if m=='full':
                        counts[len(z['options'])]+=1
                    if m in CFG['plans'] and z['values']:
                        k,_,reps,_=CFG['plans'][m]
                        assert len(z['values'])==len(z['options'])<=k
                        assert z['simulations']+z['reused']==max(1,reps)*len(z['options'])
            assert logs['full']['steps']==logs['cache']['steps']
        paired.extend(compare(scene,rows))
    table(OUT/'paired.csv',paired)
    with (OUT/'diagnosis/decisions.csv').open() as f:
        decisions=list(DictReader(f))
    imitation=[]
    for scene in ['all',*CFG['scenes']]:
        d=[r for r in decisions if scene in ('all',r['scene'])]
        changed=[r for r in d if int(r['changed'])]
        imitation.append(dict(scene=scene,n=len(d),changed=len(changed),
                              keep=len(d)-len(changed),copied=sum(int(r['copied']) for r in d),
                              changes_copied=sum(int(r['copied']) for r in changed)))
    table(OUT/'imitation.csv',imitation)
    save(OUT/'audit.json',dict(commit=git('rev-parse','HEAD'),actor=digest(WEIGHT),bmf=bmf,
        student=digest(HEAD),episodes=len(methods)*len(keys('main')),steps=nstep,
        full_options=counts,paired_workload=True,cache_equal=True))
    print(read(OUT/'audit.json'))


if __name__=='__main__':
    analyze()
