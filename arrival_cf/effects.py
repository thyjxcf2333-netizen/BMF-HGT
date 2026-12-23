"""Descriptive decomposition of realized gains after the forecasts are locked."""
from functools import lru_cache
from collections import defaultdict
from statistics import mean
from .common import N,scene,OUT,table
from .freeze import states


@lru_cache(None)
def arrivals(load,case):
    return {o.id:o.arrival for o in scene(load,case).orders}


def effects():
    rows=[]
    groups=defaultdict(list)
    for (load,case,k),g in states('test').items():
        a=next(r for r in g if r['eft']==r['node'])
        if int(a['arrived'])==N:
            continue
        future=[i for i,t in arrivals(load,case).items() if t>int(a['time'])]
        assert len(future)==N-int(a['arrived'])
        for r in g:
            if r==a:
                continue
            delta=[int(u)-int(v) for u,v in zip(a['flows'].split(),r['flows'].split(),strict=True)]
            hidden=sum(delta[i] for i in future)/N
            truth=float(r['actual_gain'])
            assert sum(delta)/N==truth
            b,c=float(r['B_gain']),float(r['C_gain'])
            row=dict(load=load,case=case,step=k,node=r['node'],visible_gain=truth-hidden,
                     future_gain=hidden,adjustment=c-b,B_error=abs(b-truth),C_error=abs(c-truth))
            rows.append(row)
            groups[load,hidden!=0].append(row)
    table(OUT/'effects.csv',rows)
    table(OUT/'effects_groups.csv',[dict(load=l,future_net_changed=int(flag),n=len(g),
        mean_abs_future=mean(abs(r['future_gain']) for r in g),
        mean_abs_adjustment=mean(abs(r['adjustment']) for r in g),
        B=mean(r['B_error'] for r in g),C=mean(r['C_error'] for r in g))
        for (l,flag),g in sorted(groups.items())])


if __name__=='__main__':
    effects()
