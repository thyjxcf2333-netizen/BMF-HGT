"""Evaluate the frozen heads before any closed-loop decisions."""
from multiprocessing import get_context
import numpy as np
from .learn import MODELS, predictor, features
from .common import *

EVAL=OUT/'holdout'
METHODS=['zero','mean','nominal',*CFG['variants'],'visible']


@torch.inference_mode()
def test_case(case):
    env=Active(scene(case))
    net=actor()
    heads={m:predictor(m) for m in CFG['variants']}
    mu=read(MODELS/'metadata.json')['train_mean']
    # Finish predictions without access to the stored counterfactual labels.
    predictions=[]
    t=0
    while not env.done:
        x=env.observe()
        original=choose(net,x)
        opts=alternatives(x,original)
        if opts:
            inputs=features(x,opts,net)
            paths=visible(net,x,opts)
            scores={m:f(inputs) for m,f in heads.items()}
            for k,opt in enumerate(opts[1:]):
                gap=inputs[k]['nominal']
                predictions.append(dict(case=case,step=t,order=opt.order,task=opt.task,
                    local_node=opts[0].node,edge=opt.node,original=original.node,
                    pending=inputs[k]['pending'],active=len(x.orders),
                    zero=[0]*6,mean=mu,nominal=[0,gap/N,0,gap,0,0],
                    **{m:y[k] for m,y in scores.items()},visible=paths[k]))
        env.step(original)
        t+=1
    env.check()
    obs=read(OUT/'pairs'/f'{case}.json')
    labels={(b['step'],a[2]):y for b in obs['branches'] for a,y in zip(b['options'][1:],b['targets'],strict=True)}
    assert len(labels)==len(predictions) and obs['group']=='holdout'
    for row in predictions:
        row['truth']=labels.pop((row['step'],row['edge']))
    assert not labels
    return predictions


def interval(measures,counts):
    # Resample entire cases, not correlated decisions within a case.
    rng=np.random.default_rng(CFG['seed'])
    idx=rng.integers(len(counts),size=(CFG['bootstrap'],len(counts)))
    draws=np.array(measures)[idx].sum(axis=1)/np.array(counts)[idx].sum(axis=1)
    return list(map(float,np.quantile(draws,[.025,.975])))


def metrics(rows):
    result=[]
    case=np.array([r['case'] for r in rows])
    keys=sorted(set(case))
    masks=[case==key for key in keys]
    counts=[s.sum() for s in masks]
    for i,name in enumerate(CFG['targets']):
        y=np.array([r['truth'][i] for r in rows])
        x0=np.array([r['local'][i] for r in rows])
        for method in METHODS:
            x=np.array([r[method][i] for r in rows])
            error=x-y
            diff=np.abs(error)-np.abs(y)
            vs_local=np.abs(error)-np.abs(x0-y)
            good=np.sign(x)==np.sign(y)
            ci=interval([diff[s].sum() for s in masks],counts)
            ci_loc=interval([vs_local[s].sum() for s in masks],counts)
            result.append(dict(target=name,method=method,n=len(y),negative=int(sum(y<0)),
                zero=int(sum(y==0)),positive=int(sum(y>0)),mae=np.abs(error).mean(),
                rmse=np.sqrt((error**2).mean()),bias=error.mean(),
                corr=np.corrcoef(x,y)[0,1] if min(np.ptp(x),np.ptp(y))>1e-10 else '',
                hit=good[y!=0].mean() if any(y!=0) else '',balanced=.5*(good[y>0].mean()+good[y<0].mean()) if any(y>0) and any(y<0) else '',
                tied_mae=np.abs(error[y==0]).mean() if any(y==0) else '',
                diff_zero=diff.mean(),lo=ci[0],hi=ci[1],diff_local=vs_local.mean(),
                local_lo=ci_loc[0],local_hi=ci_loc[1]))
    return result


def flat(row):
    return {**{k:v for k,v in row.items() if not isinstance(v,list)},
            **{m+'_'+key:row[m][i] for i,key in enumerate(CFG['targets']) for m in ['truth']+METHODS}}


if __name__=='__main__':
    setup()
    EVAL.mkdir(exist_ok=False)
    with get_context('fork').Pool(CFG['workers']) as pool:
        rows=[row for part in pool.map(test_case,cases('holdout')) for row in part]
    table(EVAL/'predictions.csv',[flat(r) for r in rows])
    summary=metrics(rows)
    table(EVAL/'metrics.csv',summary)
    table(EVAL/'pending.csv',[dict(subset=label,**m) for label,group in [
        ('queued',[r for r in rows if r['pending']]),('clear',[r for r in rows if not r['pending']])]
        for m in metrics(group) if m['target'] in ('wait','flow')])
    save(EVAL/'metadata.json',dict(commit=git('rev-parse','HEAD'),cases=list(cases('holdout')),
        actor=digest(WEIGHT),weights={k:digest(MODELS/f'{k}.pt') for k in CFG['variants']}))
    for r in summary[:14]:
        print(r['target'],r['method'],round(r['mae'],4),round(r['balanced'],3))
