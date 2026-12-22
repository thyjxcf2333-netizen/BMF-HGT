"""Equal-weight paired case inference. Loss and simulation cost are diagnostics."""
from collections import defaultdict
from itertools import combinations
from statistics import mean
import numpy as np
from .base import CFG,OUT,LOADS,IDS,check,read,table,meta,save,trigger,head


def resample(n):
    return np.random.default_rng(CFG['bootstrap_seed']).integers(n,size=(CFG['draws'],n))


def interval(x):
    return np.quantile(x,[.025,.975])


def summarize_risk():
    rule=meta('freeze')['rule']
    metrics,profiles,ci,detail=[],[],[],[]
    for split in IDS:
        source=read(split+'_labels')
        for load in LOADS:
            rows=[]
            ids=IDS[split]
            counts=np.zeros((len(ids),6))
            for r in source:
                if r['load']!=load:
                    continue
                x={k:int(r[k]) for k in CFG['risk']['cuts']}
                yes=int(trigger(x,rule))
                y=int(r['fail'])
                loss=float(r['loss'])
                counts[ids.index(int(r['case']))]+=np.array([1,yes,y,yes*y,loss,yes*loss])
                rows.append(dict(**r,hit=yes))
            n,t,f,tp,total,covered=counts.sum(0)
            row=dict(split=split,load=load,n=int(n),triggered=int(t),failures=int(f),tp=int(tp),
                     fp=int(t-tp),fn=int(f-tp),tn=int(n-t-f+tp),prevalence=f/n,accuracy=(n-t-f+2*tp)/n,
                     precision=tp/t,recall=tp/f,rate=t/n,coverage=covered/total,
                     lift=tp/t/(f/n),loss=total/n,miss_loss=total/f)
            metrics.append(row)
            if split=='test':
                detail.extend(rows)
                n,t,f,tp,total,covered=counts[resample(len(ids))].sum(1).T
                for name,vals in dict(accuracy=(n-t-f+2*tp)/n,precision=tp/t,recall=tp/f,
                                      rate=t/n,coverage=covered/total,lift=tp/t/(f/n),loss=total/n).items():
                    lo,hi=interval(vals)
                    ci.append(dict(load=load,metric=name,estimate=row[name],lo=lo,hi=hi))
            for field,cuts in dict(**CFG['risk']['cuts'],hit=[0],up=[0],down=[0]).items():
                for cut in cuts:
                    for gt in (False,True):
                        g=[r for r in rows if (int(r[field])>cut)==gt]
                        if g:
                            profiles.append(dict(split=split,load=load,field=field,cut=cut,side='>' if gt else '<=',
                                        n=len(g),failure=mean(int(r['fail']) for r in g),
                                        loss=mean(float(r['loss']) for r in g),
                                        own=mean(float(r['own'])/16 for r in g),
                                        other=mean(float(r['other'])/16 for r in g)))
    for name,data in [('risk',metrics),('risk_intervals',ci),('profiles',profiles),('classified',detail)]:
        table(OUT/(name+'.csv'),data)
    return [r for r in metrics if r['split']=='test']


def summarize_closed():
    g=defaultdict(list)
    rows=read('episodes')
    for r in rows:
        g[r['load'],int(r['case']),r['method']].append(r)
    metrics='flow throughput ms peak_mib eligible triggers changes branches steps potential search_ms'.split()
    ids=IDS['test']
    matched=[]
    assert len(g)==3*4*len(ids)
    values={}
    for load in LOADS:
        for m in 'ABCD':
            mat=[]
            for c in ids:
                group=g[load,c,m]
                assert sorted(int(r['repeat']) for r in group)==list(range(CFG['random_repeats'] if m=='C' else 1))
                result={k:(max if k=='peak_mib' else mean)(float(r[k]) for r in group) for k in metrics}
                matched.append(dict(load=load,case=c,method=m,**result))
                mat.append(list(result.values()))
            values[load,m]=np.array(mat)
    idx=resample(len(ids))
    summary,contrasts,cost=[],[],[]
    for load in LOADS+['all']:
        for m in 'ABCD':
            if load=='all':
                cube=np.stack([values[l,m] for l in LOADS])
                mat=cube.mean(0)
                mat[:,3]=cube[:,:,3].max(0)
                values[load,m]=mat
            mat=values[load,m]
            nested={k:(mat[:,j].max() if j==3 else mat[:,j].mean()) for j,k in enumerate(metrics)}
            summary.append(dict(load=load,method=m,**nested))
        for left,right in combinations('DCBA',2):
            for j,k in enumerate(metrics):
                if j>3:
                    continue
                a,b=values[load,left][:,j],values[load,right][:,j]
                reduce=np.max if j==3 else np.mean
                d=reduce(a)-reduce(b)
                lo,hi=interval(reduce(a[idx],axis=1)-reduce(b[idx],axis=1))
                win=(a>b) if k=='throughput' else (a<b)
                contrasts.append(dict(load=load,left=left,right=right,metric=k,diff=d,lo=lo,hi=hi,
                               wins=int(sum(win)),ties=int(sum(a==b)),losses=int(len(ids)-sum(win)-sum(a==b))))
        a,b,c,d=[values[load,m].mean(0) for m in 'ABCD']
        cost.append(dict(load=load,c_d_steps=c[8]/d[8],c_d_branches=c[7]/d[7],c_d_ms=c[2]/d[2],
                    d_b_steps=d[8]/b[8],d_b_ms=d[2]/b[2],d_b_search=d[10]/b[10],
                    d_gain=a[0]-d[0],b_gain=a[0]-b[0],retain=(a[0]-d[0])/(a[0]-b[0]) if a[0]>b[0] else None))
    for name,data in [('matched',matched),('summary',summary),('contrasts',contrasts),('cost',cost)]:
        table(OUT/(name+'.csv'),data)
    return cost,contrasts


def gate(risk,ratios,comparisons):
    cfg=CFG['gate']
    overall=ratios[-1]
    checks=dict(precision=mean(r['lift'] for r in risk)>=cfg['precision_lift'],
                coverage=mean(r['coverage'] for r in risk)>=cfg['min_coverage'],
                budget=all(abs(r[key]-1)<=cfg['match_tolerance'] for r in ratios[:-1]
                           for key in ('c_d_steps','c_d_branches')),
                retention=overall['retain'] is not None and overall['retain']>=cfg['retain'],
                step_saving=overall['d_b_steps']<=cfg['max_step_share'],
                time_saving=overall['d_b_ms']<=cfg['max_time_share'])
    for right in ('A','C'):
        subset=[r for r in comparisons if r['left']=='D' and r['right']==right and r['metric']=='flow']
        assert len(subset)==4
        checks['beat_'+right]=all(r['hi' if r['load']=='all' else 'diff']<0 for r in subset)
    save('gate',dict(commit=head(),checks={k:bool(v) for k,v in checks.items()},passed=all(checks.values())))


if __name__=='__main__':
    check()
    gate(summarize_risk(),*summarize_closed())
