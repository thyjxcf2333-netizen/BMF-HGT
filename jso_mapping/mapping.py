"""Audit graph fields and necessary conditions, independent of task ordering."""
from collections import defaultdict
from statistics import mean
from fractions import Fraction
import re
from .common import P, TABLE, K, EDGE, OUT, save, graphs, read

UL=P['tx_w']
DL=P['rx_w']
POWER=P['kappa']*P['local_cycles_per_s']**P['zeta']


def bounds(graph):
    pairs,pred,succ=graph
    u=[x*8/(12*K) for x,y in pairs]
    d=[y*8/(12*K) if not succ[j] else 0 for j,(x,y) in enumerate(pairs)]
    comp=[x/(3*K) for x,y in pairs]
    # With strict Ready, each successor's upload must wait for predecessor CPU.
    # Earliest release even with unlimited links and unlimited compute slots.
    releases=[]
    finish=[]
    for i,parents in enumerate(pred):
        releases.append(max((finish[p] for p in parents),default=0.))
        finish.append(releases[i]+u[i]+comp[i])
    cp=max(t+dt for t,dt in zip(finish,d))
    # At each release cut, remaining uploads must all traverse the single
    # link. The last of these must still execute and (if exit) return.
    cut=remaining=0.
    tail=float('inf')
    for i in sorted(range(len(u)),key=releases.__getitem__,reverse=True):
        remaining+=u[i]
        tail=min(tail,comp[i]+d[i])
        cut=max(cut,releases[i]+remaining+tail)
    return dict(local_ms=sum(comp)*2.5,ul_ms=sum(u),dl_ms=sum(d),
                path_ms=cp,simple_floor_ms=max(cp,sum(u)),ready_floor_ms=max(cp,cut),
                remote_j=(UL*sum(u)+DL*sum(d))/1000)


def run():
    groups=defaultdict(list)
    for n,i,data,g in graphs():
        pairs,pred,succ=g
        args=dict(re.findall(rb'--(\w+) ([\d.]+)',data.splitlines()[1]))
        ccr=Fraction(args[b'ccr'].decode())
        match=sum(round(Fraction(y,1)/ccr)==x for x,y in pairs)
        edges=EDGE.findall(data)
        aligned=sum(int(z)==pairs[int(j)-1][1] for j,_,z in edges)
        assert match==n and aligned==len(edges)
        assert all(int(args[b'mindata'])<=y<=int(args[b'maxdata']) for x,y in pairs)
        groups[n].append(dict(n=n,index=i,ccr=float(ccr),mindata=int(args[b'mindata']),
            maxdata=int(args[b'maxdata']),fat=float(args[b'fat']),density=float(args[b'density']),
            regular=float(args[b'regular']),tasks_match=match,edges_match=aligned,
            exits=succ.count([]),**bounds(g)))
    save('fields.csv',sum(groups.values(),[]))
    points={(int(r['fig']),int(r['n']),r['method']):float(r['estimate'])
            for r in read(OUT/'markers.csv') if r['dpi']=='1008'}
    totals=[]
    for n,group in groups.items():
        v={k:mean(r[k] for r in group) for k in bounds_fields+('exits',)}
        loc=float(TABLE[n]['Local'])
        rem=float(TABLE[n]['Remote'])
        e=points[4,n,'remote']
        local_j=points[4,n,'local']
        power=local_j*1000/loc
        assert round(v['local_ms'],2)==loc
        # Average preserves linear inequalities. No assumption about upload
        # size for upper bound, only one serial uplink and exit payloads.
        cap=(rem*UL+v['dl_ms']*DL)/1000
        min_dl=(1000*e-rem*UL)/DL
        ratio_cost=.5*(rem/loc+e/local_j)
        row=dict(n=n,table_ms=rem,**v,fig4_local_j=local_j,fig4_remote_j=e,
                 power_w=power,kappa_equiv=power/1.2e9**3,freq_equiv_hz=(power/P['kappa'])**(1/3),
                 table_local_j=POWER*loc/1000,ref22_local_j=6.4*loc/1000,
                 energy_upper_j=cap,min_return_ms=min_dl,min_return_factor=min_dl/v['dl_ms'],
                 min_kB_per_exit=min_dl*1.5/v['exits'],fig5_cost=points[5,n,'remote'],
                 cost_ratio_of_means=ratio_cost,ready_gap_ms=v['ready_floor_ms']-rem,
                 raw_byte_ul_ms=v['ul_ms']*K/1000)
        totals.append(row)
        print(n,*(round(row[k],4) for k in ('table_ms','ready_floor_ms','remote_j',
                  'energy_upper_j','fig4_remote_j','min_return_factor','min_kB_per_exit',
                  'cost_ratio_of_means','fig5_cost')))
    save('necessary.csv',totals)


bounds_fields=('local_ms','ul_ms','dl_ms','path_ms','simple_floor_ms','ready_floor_ms','remote_j')
if __name__=='__main__':
    run()
