"""Paired scene bootstrap. A full ID, including both arrival regimes, is the resampling unit."""
import sys
from bisect import bisect_right
from collections import Counter
from statistics import mean
import numpy as np
from .common import *
from .run import digests


def seal():
    assert meta('pilot')['code']==digests()
    files=['analysis.py','review.py','test_policy.py']
    save('seal',dict(commit=head(),inputs=sha(OUT/'inputs.csv'),code=digests(),
        analysis={f:sha(ROOT/f) for f in files}))


def ci(x):
    valid=np.isfinite(x[1:])
    bounds=np.quantile(x[1:][valid],[.025,.975]) if valid.any() else ['','']
    return dict(value=x[0] if np.isfinite(x[0]) else '',lo=bounds[0],hi=bounds[1],valid=int(valid.sum()))


def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)


def weighting(split):
    cases=sorted({int(r['case']) for r in read('inputs.csv') if r['split']==split})
    n=len(cases)
    draws=np.random.default_rng(C['bootstrap']).integers(n,size=(C['draws'],n))
    return {i:j for j,i in enumerate(cases)},np.vstack([np.ones(n),[np.bincount(x,minlength=n) for x in draws]])


def buckets(r):
    full=int(r['arrived'])==N
    dense=int(r['dense'])
    return ['all','target' if int(r['target']) else 'other',
         'actual_'+r['load']+'_'+str(int(full)),
         'observable_'+str(dense)+'_'+r['quiet'],
         'plan_target' if dense and full else 'plan_other']


def one_step(rows,index,W):
    groups=defaultdict(list)
    for r in rows:
        for b in buckets(r):
            groups[b].append(r)
    summary=[]
    intervals=[]
    data={}
    for b,g in groups.items():
        arr=np.zeros((len(index),12))
        for r in g:
            i=index[int(r['case'])]
            y=float(r['D'])>0
            h=int(r['alarm'])
            v=float(r['net'])
            arr[i]+=[1,h,y,h*y,v,v>0,v<0,h and v==0,int(r['extra'])>0,
                h and int(r['arrived'])<N,float(r['future_effect'] or 0),v*v]
        n,alerts,pos,tp,total,better,worse,ties,eligible,incomplete,eff,_=(W@arr).T
        vals=dict(precision=ratio(tp,alerts),recall=ratio(tp,pos),rate=ratio(alerts,n),
              net_alert=ratio(total,alerts),net_state=ratio(total,n),future_effect=ratio(eff,incomplete))
        data[b]=vals
        summary.append(dict(group=b,states=int(n[0]),eligible=int(eligible[0]),scenes=len({key(r)[:2] for r in g}),
            ids=len({r['case'] for r in g}),alert_ids=int((arr[:,1]>0).sum()),
            alerts=int(alerts[0]),opportunities=int(pos[0]),tp=int(tp[0]),fp=int(alerts[0]-tp[0]),
            fn=int(pos[0]-tp[0]),positive=int(better[0]),negative=int(worse[0]),zero=int(ties[0]),
            gross_gain=sum(max(0,float(r['net'])) for r in g),loss=sum(min(0,float(r['net'])) for r in g),
            net=total[0],incomplete_alerts=int(incomplete[0]),
            **{k:v[0] if np.isfinite(v[0]) else '' for k,v in vals.items()}))
    for left,right in [('target','other'),('plan_target','plan_other'),('actual_burst_1','actual_burst_0')]:
        if left in data and right in data:
            data[left+'_minus_'+right]={k:data[left][k]-data[right][k] for k in ('net_alert','net_state')}
    for b,v in data.items():
        intervals.extend(dict(group=b,metric=k,**ci(x)) for k,x in v.items())
    return summary,intervals


def strata(rows):
    groups=defaultdict(list)
    limits=dict(active=[9,13],ready=[3,5],legal=[5,9],step=[16,32,48],remaining=[17,33,49],
                free_cpu=[5,8],free_m=[4,8])
    alerts=[r for r in rows if int(r['alarm'])]
    for r in alerts:
        combo=[]
        for k,cut in limits.items():
            h=bisect_right(cut,int(r[k]))
            combo.append(h)
            groups[k,str(h)].append(r)
        groups['combined','.'.join(map(str,combo))].append(r)
    table=[]
    for (feature,bin_id),rs in sorted(groups.items()):
        a=[float(r['net']) for r in rs if int(r['target'])]
        b=[float(r['net']) for r in rs if not int(r['target'])]
        table.append(dict(feature=feature,bin=bin_id,target=len(a),other=len(b),
            target_mean=mean(a) if a else '',other_mean=mean(b) if b else '',
            diff=mean(a)-mean(b) if a and b else '',overlap=min(len(a),len(b))))
    balance=[]
    for k in [*limits,'combined']:
        sub=[z for z in table if z['feature']==k]
        matched=sum(z['overlap'] for z in sub)
        means=[]
        for f in [1,0]:
            v=[int(r[k]) for r in alerts if int(r['target'])==f] if k!='combined' else []
            means.append(mean(v) if v else '')
        balance.append(dict(feature=k,target_mean=means[0],other_mean=means[1],
            pairs_possible=matched,overlap_diff=sum(z['overlap']*z['diff'] for z in sub if z['overlap'])/matched if matched else ''))
    return table,balance


def closed(episodes,actions,index,W):
    timing=[]
    contrasts=[]
    for group,flag in [('all',None),('dense','1'),('sparse','0')]:
        sub=[r for r in episodes if flag is None or r['dense']==flag]
        keys={(r['load'],r['case']) for r in sub}
        points={}
        values={}
        for m in 'RJS':
            eps=sorted((r for r in sub if r['method']==m),key=lambda r:(r['case'],r['load']))
            acts=[r for r in actions if (r['load'],r['case']) in keys and r['method']==m]
            weights=W[:,[index[int(r['case'])] for r in eps]]
            data={k:np.array([float(r[k]) for r in eps]) for k in ('flow','calls','steps','branches','ms','gate_ms')}
            avg={k:weights@v/weights.sum(1) for k,v in data.items()}
            points[m]=avg
            values[m]=data
            times=np.array([int(r['ns'])/1e6 for r in acts])
            gates=np.array([int(r['gate_ns'])/1e6 for r in acts])
            timing.append(dict(group=group,method=m,episodes=len(eps),flow=avg['flow'][0],
                sd=data['flow'].std(ddof=1),n=len(acts),eligible=sum(int(r['legal'])>1 for r in acts),
                enabled=sum(int(r['enabled']) for r in acts),calls=int(data['calls'].sum()),
                call_rate=data['calls'].sum()/len(acts),
                multi_rate=data['calls'].sum()/sum(int(r['multi']) for r in eps),branches=int(data['branches'].sum()),
                steps=int(data['steps'].sum()),ms=times.mean(),p50=np.median(times),p95=np.percentile(times,95),
                maximum=times.max(),timeouts=int((times>C['limit_ms']).sum()),rate=(times>C['limit_ms']).mean(),
                trigger_us=gates.mean()*1000,trigger_p95_us=np.percentile(gates,95)*1000))
        for m,b in [('S','R'),('J','R'),('S','J')]:
            p,q=points[m],points[b]
            d=values[b]['flow']-values[m]['flow']
            for metric,x in dict(saving=q['flow']-p['flow'],pct=100*(1-p['flow']/q['flow']),
                                 ms_saved=q['ms']-p['ms'],calls_saved=q['calls']-p['calls'],
                                 steps_saved=q['steps']-p['steps']).items():
                contrasts.append(dict(group=group,left=m,right=b,metric=metric,win=int((d>0).sum()),
                    tie=int((d==0).sum()),lose=int((d<0).sum()),**ci(x)))
    return timing,contrasts


def compute(split):
    index,W=weighting(split)
    rows=read(split+'_states.csv')
    one,bounds=one_step(rows,index,W)
    cells,balance=strata(rows)
    times,paired=closed(read(split+'_episodes.csv'),read(split+'_actions.csv.gz'),index,W)
    def positive(x):
        return x is not None and x['valid']==C['draws'] and x['lo']>0
    def check(k):
        return positive(next((r for r in bounds if r['group']==k and r['metric']=='net_alert'),None))
    def contrast(b,m):
        return next(r for r in paired if r['group']=='all' and r['left']=='S' and r['right']==b and r['metric']==m)
    tests=dict(target=check('target'),gap=check('target_minus_other'),flow=positive(contrast('R','saving')),
        lower_cost=all(contrast('J',k)['value']>0 for k in ('calls_saved','steps_saved','ms_saved')),
        latency=all(r['p95']<=C['limit_ms'] and r['rate']<=C['timeout'] for r in times if r['method']!='R'))
    return dict(groups=one,intervals=bounds,strata=cells,balance=balance,timing=times,paired=paired),{k:bool(v) for k,v in tests.items()}


if __name__=='__main__':
    if sys.argv[1]=='seal':
        seal()
    else:
        tables,gates=compute('test')
        for name,data in tables.items():
            write(name+'.csv',data)
        save('gate',dict(commit=head(),numeric=gates,noninferiority='not specified',
             decision='review only' if all(gates.values()) else 'stop',steps=meta('test')['steps']+meta('pilot')['steps'],
             seconds=meta('test')['seconds']+meta('pilot')['seconds']))
        print(gates)
