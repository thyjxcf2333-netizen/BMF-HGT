"""Offline scoring. Ratios pool denominators within load, errors first average by case."""
from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
from .common import CFG,IDS,LOADS,N,read,table,OUT,head,meta,save,check,sha
from .freeze import states,choose

METHODS=['A','B','C','D','Bstep']
RATIOS={'accuracy':('correct','signed'),'recall':('positive_hit','positive'),
        'harm_fpr':('false_positive','negative'),'harm_recall':('negative_hit','negative'),
        'ranking':('ordered','pairs'),'top':('best','states'),'harm_rate':('harm','states'),
        'recommend_rate':('changes','states'),'benefit_rate':('benefit','states'),
        'precision':('benefit','changes')}
MEANS={'gain_mae':('abs_error','alts'),'zero_mae':('zero_error','alts'),
       'net_gain':('benefit_sum','states'),'regret':('regret_sum','states'),
       'flow_mae':('flow_error','full_n'),'visible_mae':('visible_error','visible_n')}


def score(g,m,margin,c):
    c['states']+=1
    sel=choose(g,m,margin)
    gain=float(sel['actual_gain'])
    best=max(float(r['actual_gain']) for r in g)
    c['best']+=int(gain==best)
    c['changes']+=int(sel['node']!=sel['eft'])
    c['benefit']+=int(gain>0)
    c['harm']+=int(gain<0)
    c['benefit_sum']+=gain
    c['regret_sum']+=best-gain
    for a,b in combinations(g,2):
        d=float(a['actual_gain'])-float(b['actual_gain'])
        p=float(a[m+'_gain'])-float(b[m+'_gain'])
        c['pairs']+=int(d!=0)
        c['ordered']+=int(d*p>0)
    for r in g:
        if m!='A':
            c['full_n']+=1
            c['flow_error']+=abs(float(r[m+'_flow'])-float(r['actual_flow']))
        if m in ('B','Bstep'):
            c['visible_n']+=1
            c['visible_error']+=abs(float(r[m+'_visible'])-float(r['actual_flow']))
        if r['node']==r['eft']:
            continue
        y,p=float(r['actual_gain']),float(r[m+'_gain'])
        c['alts']+=1
        c['abs_error']+=abs(y-p)
        c['zero_error']+=abs(y)
        c['positive']+=int(y>0)
        c['negative']+=int(y<0)
        c['signed']+=int(y!=0)
        c['correct']+=int(y*p>0)
        c['positive_hit']+=int(y>0 and p>0)
        c['negative_hit']+=int(y<0 and p<0)
        c['false_positive']+=int(y<0 and p>0)
    return sel


def moments(groups,index):
    stats={}
    for key,(a,b) in {**MEANS,**RATIOS}.items():
        x,y=(np.array([r[f] for r in groups],float) for f in (a,b))
        if not y.sum():
            continue
        if key in MEANS:
            vals=np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
            stats[key]=np.r_[np.nanmean(vals),np.nanmean(vals[index],axis=1)]
        else:
            num=np.r_[x.sum(),x[index].sum(1)]
            den=np.r_[y.sum(),y[index].sum(1)]
            stats[key]=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
    return stats


def metrics():
    margin=meta('frozen')['margin']
    groups=defaultdict(Counter)
    chosen=[]
    for (l,i,k),g in states('test').items():
        s='early' if int(g[0]['arrived'])<N else 'late'
        for m in METHODS:
            one=Counter()
            rec=score(g,m,margin,one)
            for scope in (s,'all'):
                groups[scope,l,m,i].update(one)
            chosen.append(dict(load=l,case=i,step=k,phase=s,method=m,eft=rec['eft'],node=rec['node'],
                estimate=rec[m+'_gain'],actual=rec['actual_gain'],regret=one['regret_sum']))
    table(OUT/'recommendations.csv',chosen)
    cases=IDS['test']
    idx=np.random.default_rng(CFG['bootstrap']).integers(len(cases),size=(CFG['draws'],len(cases)))
    point,ci,macro={},[],[]
    totals=[]
    for s in ('early','late','all'):
        for l in LOADS:
            for m in METHODS:
                rows=[groups[s,l,m,i] for i in cases]
                sm=Counter()
                for r in rows:
                    sm.update(r)
                totals.append(dict(scope=s,load=l,method=m,**{k:sm[k] for k in sorted(
                    {key for row in groups.values() for key in row})}))
                point[s,l,m]=moments(rows,idx)
        for m in METHODS:
            keys=set.intersection(*(set(point[s,l,m]) for l in LOADS))
            point[s,'macro',m]={k:np.mean([point[s,l,m][k] for l in LOADS],axis=0) for k in sorted(keys)}
        for l in [*LOADS,'macro']:
            for m in METHODS:
                macro.append(dict(scope=s,load=l,method=m,**{k:point[s,l,m].get(k,[''])[0] for k in [*MEANS,*RATIOS]}))
            for left,right in [('C','B'),('C','Bstep'),('D','B'),('C','D'),('C','A'),('B','A')]:
                for key,x in point[s,l,left].items():
                    if key not in point[s,l,right]:
                        continue
                    d=x-point[s,l,right][key]
                    lo,hi=np.nanquantile(d[1:],[.025,.975])
                    ci.append(dict(scope=s,load=l,left=left,right=right,metric=key,diff=d[0],lo=lo,hi=hi))
    table(OUT/'counts.csv',totals)
    table(OUT/'metrics.csv',macro)
    table(OUT/'paired.csv',ci)
    return point


def cost():
    data=read('test_effort')
    stats=[]
    for s in ['early','late','all']:
        for l in [*LOADS,'all']:
            rows=[r for r in data if (l=='all' or r['load']==l) and
                (s=='all' or (int(r['arrived'])<N)==(s=='early'))]
            for m in METHODS:
                times=np.array([int(r['a_ns' if m=='A' else m+'_ns'])/1e6 for r in rows])
                stats.append(dict(scope=s,load=l,method=m,states=len(rows),
                       branches=sum(int(r.get(m+'_branches',0)) for r in rows),
                       steps=sum(int(r.get(m+'_steps',0)) for r in rows),
                       ms=times.mean(),median_ms=np.median(times)))
    table(OUT/'budget.csv',stats)
    return stats


def evaluate(point,stats):
    cfg=CFG['gate']
    result={}
    for b in ['B','Bstep']:
        c=point['early','macro','C']
        x=point['early','macro',b]
        step_errors=[]
        for l in LOADS:
            v={r['method']:r for r in stats if r['scope']=='early' and r['load']==l}
            step_errors.append(1-v['Bstep']['steps']/v['C']['steps'])
            assert v['C']['branches']==v['B']['branches']==v['D']['branches']
        checks=dict(mae_gain=c['gain_mae'][0]<=x['gain_mae'][0]*(1-cfg['relative_mae']),
           ci=np.quantile((c['gain_mae']-x['gain_mae'])[1:],.975)<0,
           loads=sum(point['early',l,'C']['gain_mae'][0]<point['early',l,b]['gain_mae'][0] for l in LOADS)>=2,
           ranking=c['ranking'][0]>x['ranking'][0],harm_fpr=c['harm_fpr'][0]<x['harm_fpr'][0],
           recall=c['recall'][0]>=x['recall'][0]-cfg['recall_tolerance'],
           harm_rate=c['harm_rate'][0]<x['harm_rate'][0],net_gain=c['net_gain'][0]>x['net_gain'][0],
           budget=all(0<=e<=cfg['step_tolerance'] for e in step_errors) if b=='Bstep' else True)
        result[b]={k:bool(v) for k,v in checks.items()}
    save('gate',dict(checks=result,passed=all(all(x.values()) for x in result.values()),
                  step_shortfall=step_errors,freeze=sha(OUT/'frozen.json'),commit=head()))


if __name__=='__main__':
    check()
    evaluate(metrics(),cost())
