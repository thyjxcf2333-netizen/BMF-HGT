"""Rule/threshold selection on development states and random budget calibration."""
from itertools import combinations
from multiprocessing import get_context
from collections import defaultdict
import json
import numpy as np
from .base import ROOT,OUT,CFG,LOADS,IDS,read,check,save,table,head,sha,bucket
from .closed import episode


def select(rows):
    cfg=CFG['risk']
    groups=[]
    for l in LOADS:
        data=[r for r in rows if r['load']==l]
        y=np.array([float(r['loss']) for r in data])
        cost=np.array([int(r['remaining'])*int(r['alternatives']) for r in data])
        groups.append((y,cost))
    tests=[(name,v,gt) for name,vals in cfg['cuts'].items() for v in vals for gt in (False,True)]
    masks=[[np.array([(int(r[n])>v)==gt for r in rows if r['load']==l]) for l in LOADS] for n,v,gt in tests]
    candidates=[]
    def consider(op,indices,preds):
        values=[]
        for pred,(y,cost) in zip(preds,groups):
            rate=pred.mean()
            if not cfg['min_rate']<=rate<=cfg['max_rate']:
                return
            share=cost[pred].sum()/cost.sum()
            if share>cfg['max_cost']:
                return
            values.append((y[pred].sum()/y.sum(),(y[pred]>0).mean(),rate,share))
        cov,prec,rate,share=np.mean(values,axis=0)
        rule=dict(op=op,tests=[tests[i] for i in indices])
        candidates.append(dict(rule=json.dumps(rule),coverage=cov,precision=prec,rate=rate,cost=share,count=len(indices)))
    for i,mask in enumerate(masks):
        consider('and',[i],mask)
    for i,j in combinations(range(len(masks)),2):
        for op,f in [('and',np.logical_and),('or',np.logical_or)]:
            consider(op,[i,j],[f(a,b) for a,b in zip(masks[i],masks[j])])
    assert candidates
    candidates.sort(key=lambda r:(-r['coverage'],-r['precision'],r['count']))
    table(OUT/'dev_rules.csv',candidates)
    print('feasible',len(candidates),'selected',candidates[0],flush=True)
    return json.loads(candidates[0]['rule'])


def calibrate(rule):
    jobs=[(l,c,'D',0,rule,{}) for l in LOADS for c in IDS['dev']]
    totals=defaultdict(lambda:[0,0])
    summaries=[]
    with get_context('fork').Pool(CFG['workers']) as pool:
        for row,trace in pool.imap(episode,jobs):
            summaries.append({k:v for k,v in row.items() if k not in ('peak_mib','ms','search_ms')})
            for r in trace:
                if r['size']<2:
                    continue
                for key in ('all',str(r['size']),bucket(r['size'],r['remaining'])):
                    counts=totals[r['load'],key]
                    counts[0]+=r['steps']
                    counts[1]+=r['potential']
    table(OUT/'dev_D.csv',summaries)
    rates={l:{} for l in LOADS}
    bins=[]
    for l in LOADS:
        for n in (2,3):
            for j in range(len(CFG['cost_bins'])+1):
                key=f'{n}-{j}'
                source=next(k for k in (key,str(n),'all') if totals[l,k][1])
                steps,available=totals[l,source]
                rates[l][key]=steps/available
                bins.append(dict(load=l,bin=key,source=source,steps=steps,available=available,p=steps/available))
    table(OUT/'dev_rates.csv',bins)
    return rates


if __name__=='__main__':
    check()
    assert not (OUT/'freeze.json').exists()
    rule=select(read('dev_labels'))
    rates=calibrate(rule)
    code={n:sha(ROOT/n) for n in ['base.py','closed.py','labels.py','develop.py']}
    save('freeze',dict(commit=head(),config=CFG,code=code,rule=rule,rates=rates,
                       dev=sha(OUT/'dev_labels.csv')))
