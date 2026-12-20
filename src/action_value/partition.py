"""Retrospective only. Split other-order effects by release status at intervention."""
from .common import *
import numpy as np


def partition():
    rows=[]
    for s in cases('holdout'):
        d=read(OUT/'pairs'/f'{s}.json')
        jobs=scene(s).orders
        for b in d['branches']:
            t=b['step']
            now=d['steps'][t][0]
            episode=[f['orders'] if f else d['orders'] for f in b['forks']]
            for a,k in zip(b['options'][1:],range(1,len(episode)),strict=True):
                j=a[0]
                r=dict(case=s,step=t,edge=a[2],time=now,future=sum(o.arrival>now for o in jobs))
                for status in (False,True):
                    ids=[str(o.id) for o in jobs if o.id!=j and (o.arrival>now)==status]
                    for name,fields in [('wait',[1,2]),('others_flow',[0])]:
                        y=sum(episode[k][o][i]-episode[0][o][i] for o in ids for i in fields)
                        r[name+('_future' if status else '_arrived')]=y
                for i,name in [(0,'wait'),(2,'others_flow')]:
                    assert r[name+'_future']+r[name+'_arrived']==b['targets'][k-1][i]
                rows.append(r)
    table(OUT/'release_split.csv',rows)
    for key in ('wait','others_flow'):
        f=[r[key+'_future'] for r in rows if r['future']]
        a=[r[key+'_arrived'] for r in rows if r['future']]
        print(key,len(a),sum(x!=0 for x in f),mean(map(abs,f)),mean(map(abs,a)))


if __name__=='__main__':
    partition()
