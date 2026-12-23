"""Post-test descriptive checks only. No thresholds or predictor inputs are changed."""
from collections import Counter, defaultdict
from statistics import median, mean
from .common import N, OUT, LOADS, meta, read, table
from .freeze import states, choose


def vector(row):
    return list(map(int,row['C_totals'].split()))


def diagnose():
    effort={(r['load'],int(r['case']),int(r['step'])):r for r in read('test_effort')}
    counts=defaultdict(Counter)
    examples=defaultdict(list)
    margin=meta('frozen')['margin']
    for key,rows in states('test').items():
        a=next(r for r in rows if r['eft']==r['node'])
        if int(a['arrived'])==N:
            continue
        load,case,k=key
        c=counts[load]
        e=effort[key]
        c['states']+=1
        c['fallback']+=any(int(d)>0 for d in e['distance'].split())
        b,h=(choose(rows,m,margin) for m in ('B','C'))
        c['switches']+=b!=h
        for r in rows:
            assert sum(map(int,r['flows'].split()))/N==float(r['actual_flow'])
            if r==a:
                continue
            y=float(r['actual_gain'])
            by,hy=(float(r[m+'_gain']) for m in ('B','C'))
            draws=[(u-v)/N for u,v in zip(vector(a),vector(r),strict=True)]
            assert mean(draws)==hy
            c['alts']+=1
            c['opposing_signs']+=min(draws)<0<max(draws)
            better=abs(float(r['C_flow'])-float(r['actual_flow']))<abs(float(r['B_flow'])-float(r['actual_flow']))
            c['better_level']+=better
            c['better_level_worse_gain']+=better and abs(hy-y)>abs(by-y)
            if h==r and b==a and y!=0:
                examples[load,'harm' if y<0 else 'benefit'].append(dict(load=load,case=case,
                    step=k,time=r['time'],arrived=r['arrived'],order=r['order'],task=r['task'],
                    eft=r['eft'],node=r['node'],B_gain=by,C_gain=hy,D_gain=r['D_gain'],
                    actual_gain=y,base=a['actual_flow'],alternative=r['actual_flow'],
                    draws=' '.join(map(str,draws)),donors=e['donors']))
    picked=[]
    for (load,kind),items in sorted(examples.items()):
        mid=median(d['actual_gain'] for d in items)
        picked.append(dict(kind=kind,n=len(items),**min(items,key=lambda d:abs(d['actual_gain']-mid))))
    table(OUT/'examples.csv',picked)
    table(OUT/'diagnostic.csv',[dict(load=l,**counts[l]) for l in LOADS])


if __name__=='__main__':
    diagnose()
