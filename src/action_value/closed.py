"""Repeated offline interventions with a frozen task selector. No PPO update."""
from multiprocessing import get_context
from .common import *
from .learn import features,predictor
from .evaluate import interval

CLOSED=OUT/'closed'
RULES=['original','nominal',*CFG['variants'],'own','additive','visible']


def rank(mode,x,opts,net,heads):
    if mode=='nominal':
        task=next(o for o in x.orders if o.id==opts[0].order).tasks[opts[0].task]
        v=[sum(x.plant.timing(task,a.node)) for a in opts]
        return [(n-v[0])/N for n in v]
    if mode=='visible':
        pred=visible(net,x,opts)
    else:
        head=heads[mode if mode in CFG['variants'] else 'graph']
        pred=head(features(x,opts,net))
    if mode=='own':
        return [0.]+[y[3]/N for y in pred]
    if mode=='additive':
        return [0.]+[(y[2]+y[3])/N for y in pred]
    return [0.]+[y[1] for y in pred]


@torch.inference_mode()
def run(case):
    net=actor()
    heads={m:predictor(m) for m in CFG['variants']}
    sc=scene(case)
    rows=[]
    for mode in RULES:
        env=Active(sc)
        steps,decisions=[],[]
        while not env.done:
            x=env.observe()
            a=choose(net,x)
            opts=alternatives(x,a)
            chosen=a
            if opts:
                scores=None
                if mode!='original':
                    scores=rank(mode,x,opts,net,heads)
                    idx=min(range(len(opts)),key=lambda k:(scores[k],opts[k]!=a,opts[k].node))
                    chosen=opts[idx]
                decisions.append(dict(step=len(steps),original=a,options=opts,scores=scores,
                                      changed=chosen!=a))
            assert chosen[:2]==a[:2]
            _,reward,_=env.step(chosen)
            steps.append([x.time,*chosen,reward])
        orders=outcome(env)
        flow=verify(sc,steps,orders)
        rows.append(dict(case=case,mode=mode,flow=flow,choices=len(decisions),
                         changed=sum(r['changed'] for r in decisions)))
        save(CLOSED/f'{case}_{mode}.json',dict(signature=signature(sc),steps=steps,
              decisions=decisions,orders=orders,flow=flow,mode=mode,case=case))
    return rows


def aggregate(rows):
    results=[]
    def values(k):
        return {r['case']:r['flow'] for r in rows if r['mode']==k}
    for mode in RULES:
        x=values(mode)
        for ref in ('original','nominal','own'):
            base=values(ref)
            diff=[x[s]-base[s] for s in cases('closed')]
            lo,hi=interval(diff,[1]*len(diff))
            results.append(dict(mode=mode,ref=ref,flow=mean(x.values()),diff=mean(diff),
                      reduction=-100*mean(diff)/mean(base.values()),lo=lo,hi=hi,
                      win=sum(d<0 for d in diff),tie=diff.count(0),loss=sum(d>0 for d in diff)))
    return results


if __name__=='__main__':
    setup()
    CLOSED.mkdir(exist_ok=False)
    assert (OUT/'holdout/metrics.csv').is_file()
    save(CLOSED/'metadata.json',dict(commit=git('rev-parse','HEAD'),actor=digest(WEIGHT),
         cases=list(cases('closed')),methods=RULES))
    with get_context('fork').Pool(CFG['workers']) as pool:
        rows=[r for block in pool.map(run,cases('closed')) for r in block]
    table(CLOSED/'cases.csv',rows)
    results=aggregate(rows)
    table(CLOSED/'summary.csv',results)
    for r in results:
        if r['ref']=='original':
            print(r['mode'],r['flow'],r['diff'],r['win'],r['tie'],r['loss'])
