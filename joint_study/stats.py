"""Fixed conditional null and whole-case paired resampling."""
from collections import Counter
import numpy as np
from .run import code
from .common import *


def lock():
    verify()
    files=[p for p in OUT.iterdir() if p.name.startswith(('dev','freeze','history','matches','transmission','events_before'))]
    assert len(files)>=12
    save('sealed',dict(source=code(),commit=head(),data={p.name:sha(p) for p in sorted(files)}))


def interval(x):
    if np.isnan(x[0]):
        return dict(value='',lo='',hi='',valid=0)
    lo,hi=np.nanquantile(x[1:],[.025,.975])
    return dict(value=x[0],lo=lo,hi=hi,valid=int(np.isfinite(x[1:]).sum()))


def sample(split,seed):
    n=len(ids(split))
    ix=np.random.default_rng(seed).integers(n,size=(CFG['draws'],n))
    return np.vstack([np.ones(n,dtype=int),[np.bincount(r,minlength=n) for r in ix]])


def divide(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)


def single(rows,split,l,W):
    rows=[r for r in rows if r['load']==l]
    n=len(ids(split))
    assert len(rows)==K//CFG['stride']*n
    counts=defaultdict(lambda:np.zeros((n,3)))
    means=defaultdict(lambda:np.zeros(n))
    conf=np.zeros((n,4))
    for r in rows:
        i=int(r['case'])-ids(split).start
        for k in ('A','B','C','D','miss_null','gain_R','gain_T','gain_N','gain_J','gain_U','n','sim_steps'):
            means[k][i]+=float(r[k])
        y=int(float(r['D'])>0)
        h=int(float(r['predicted_D'])>0)
        means['positive'][i]+=y
        if int(r['extra']):
            counts[r['n'],r['extra']][i]+=[1,y,h]
            conf[i,2*y+h]+=1
        else:
            assert not y and not h
    result={k:W@a/len(rows) for k,a in means.items()}
    tn,fp,fn,tp=(W@conf).T
    exp=np.zeros(len(W))
    for d in counts.values():
        number,hits,alerts=(W@d).T
        exp+=np.nan_to_num(divide(hits*alerts,number))
    result.update(precision=divide(tp,tp+fp),random=divide(exp,tp+fp),lift=divide(tp-exp,tp+fp),
          recall=divide(tp,tp+fn),fpr=divide(fp,fp+tn),miss=divide(fn,tp+fn),
          delta=result['positive']-result['miss_null'],J_minus_U=result['gain_J']-result['gain_U'])
    cell=dict(load=l,states=len(rows),eligible=int(conf.sum()),tn=int(tn[0]),fp=int(fp[0]),fn=int(fn[0]),tp=int(tp[0]),
        expected_tp=exp[0],expected_positive=sum(float(r['miss_null']) for r in rows))
    return result,cell


def evaluate():
    verify()
    assert meta('sealed')['source']==code()
    rows=read('test.csv')
    episodes=read('closed.csv.gz')
    actions=read('closed_actions.csv.gz')
    W=sample('test',CFG['bootstrap'])
    V=sample('closed',CFG['bootstrap']+1)
    result={}
    counts=[]
    timings=[]
    bycase=[]
    for l in LOADS:
        d,c=single(rows,'test',l,W)
        counts.append(c)
        for m in 'RTNJU':
            g=[r for r in episodes if r['method']==m and r['load']==l]
            times=[r for r in actions if r['method']==m and r['load']==l]
            assert len(g)==len(ids('closed')) and [int(r['case']) for r in g]==list(ids('closed'))
            assert len(times)==len(g)*K
            ms=np.array([int(r['ns'])/1e6 for r in times])
            flow=np.array([float(r['flow']) for r in g])
            d['closed_'+m]=V@flow/len(flow)
            timings.append(dict(load=l,method=m,decisions=len(ms),legal=sum(int(x['legal']) for x in times),
                allowed=sum(int(x['allowed']) for x in times),branches=sum(int(x['sims']) for x in times),
                sim_steps=sum(int(x['sim_steps']) for x in times),mean_ms=ms.mean(),median_ms=np.median(ms),
                p95_ms=np.percentile(ms,95),max_ms=ms.max(),timeout=(ms>CFG['gate']['p95_ms']).mean(),
                obs_ms=np.mean([int(x['observe_ns'])/1e6 for x in times]),
                policy_ms=np.mean([int(x['policy_ns'])/1e6 for x in times]),
                env_ms=np.mean([int(x['env_ns'])/1e6 for x in times]),sd_flow=flow.std(ddof=1),
                p95_flow=np.percentile(flow,95)))
        result[l]=d
    result['macro']={k:(result[LOADS[0]][k]+result[LOADS[1]][k])/2 for k in d}
    for l,d in result.items():
        for m in 'RTNU':
            d['saving_pct_vs_'+m]=100*(1-d['closed_J']/d['closed_'+m])
            d['saving_vs_'+m]=d['closed_'+m]-d['closed_J']
    for r in episodes:
        bycase.append({k:r[k] for k in ('load','case','method','flow','sims','sim_steps')})
    write('episodes.csv',bycase)
    write('timing.csv',timings)
    write('detection.csv',counts)
    write('intervals.csv',[dict(load=l,metric=k,**interval(x)) for l,d in result.items() for k,x in d.items()])
    g=CFG['gate']
    def passes(metric,limit):
        v=interval(result['macro'][metric])
        return v['valid']==CFG['draws'] and v['lo']>limit
    check=dict(bonus=passes('D',g['bonus']) and all(result[l]['D'][0]>0 for l in LOADS),
               detection=passes('lift',g['lift']) and all(c['tp']+c['fp']>0 for c in counts),
               time=all(t['p95_ms']<=g['p95_ms'] and t['timeout']<=g['max_timeout'] for t in timings if t['method']=='J'))
    for m in 'RTN':
        check['vs_'+m]=passes('saving_pct_vs_'+m,g['closed_pct'])
    runs=[meta(s) for s in ('preflight','history','dev','freeze','test','closed')]
    steps=sum(r['steps'] for r in runs)
    seconds=sum(r['seconds'] for r in runs)
    assert steps<CFG['budget_steps'] and seconds<CFG['wall_s']
    check={k:bool(v) for k,v in check.items()}
    save('gate',dict(commit=head(),checks=check,passed=all(check.values()),steps=steps,seconds=seconds))
    print(check,steps,seconds)

if __name__=='__main__':
    if sys.argv[1]=='seal':
        lock()
    else:
        evaluate()
