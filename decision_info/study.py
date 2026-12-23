import csv, gzip, json, os, sys
from pathlib import Path
from multiprocessing import get_context
from time import perf_counter_ns
from random import Random
from itertools import chain
from eft_study.base import (scene, signature, sha, head, Simulator, EFT, completed, options)
from arrival_cf.experiment import actual
from .features import blocks
from .model import train, Predictor

ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('INFO_OUT',ROOT/'records'))
CFG=json.loads((ROOT/'config.json').read_text())
GROUPS=CFG['groups']
LOADS=CFG['loads']
N=CFG['orders']


def save(name,obj):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/(name+'.json')).open('x') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2)


def meta(name):
    return json.loads((OUT/(name+'.json')).read_text())


def stream(name,mode):
    p=OUT/(name+'.csv')
    if name in ('train','offline','joint','actions'):
        return gzip.open(str(p)+'.gz',mode+'t',newline='')
    return p.open(mode,newline='')


def write(name,rows):
    with stream(name,'x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read(name):
    with stream(name,'r') as f:
        return list(csv.DictReader(f))


def ids(split):
    lo,count=CFG[split]
    return range(lo,lo+count)


def manifest():
    old=set()
    for f in ('arrival_cf/records/inputs','eft_study/records/inputs','jso_p1_v0/records/scenarios',
              'jso_p1_v1/records/inputs','jso_p1_v2/records/inputs','jso_node/records/inputs'):
        with (ROOT.parent/(f+'.csv')).open() as stream:
            old.update(r['signature'] for r in csv.DictReader(stream))
    data=[]
    for split in ('train','offline','closed'):
        for i in ids(split):
            anchor=scene(LOADS[0],i)
            for l in LOADS:
                sc=scene(l,i)
                h=signature(sc)
                assert len(sc.orders)==N and h not in old and sc.scale==anchor.scale
                assert sc.plant==anchor.plant and len(sc.plant.edge)==CFG['edges']
                assert [(o.id,o.station,o.tasks) for o in sc.orders]==[(o.id,o.station,o.tasks) for o in anchor.orders]
                old.add(h)
                data.append(dict(split=split,load=l,case=i,signature=h))
    return data


def digest():
    files=['decision_info/'+f for f in ('config.json','protocol.md','features.py','study.py','model.py','analysis.py')]
    files+=['src/env/engine.py','src/env/model.py','src/env/audit.py','src/concurrency/scenario.py',
            'src/concurrency/dispatch.py','src/phase44/common.py','configs/phase44/scenarios.json',
            'eft_study/base.py','eft_study/config.json','arrival_cf/experiment.py']
    return {f:sha(ROOT.parent/f) for f in files}


def predict(model,obs,a,opts):
    alternatives=[b for b in opts if b!=a]
    if not alternatives:
        return a,{a:0.}
    x=blocks(obs,a,opts,model.mask)
    score={a:0.,**dict(zip(alternatives,model([x[b] for b in alternatives]),strict=True))}
    best=min(opts,key=lambda b:(-score[b],b!=a,b.node))
    return (best if score[best]>CFG['threshold'] else a),score


def labels(sc,key,split):
    env=Simulator(sc)
    rows=[]
    original=[]
    for k in range(4*N):
        obs=env.observe()
        a=EFT(obs)
        opts=options(obs,a)
        if len(opts)>1:
            features=blocks(obs,a,opts,'TRM')
            scores={}
            if split=='offline':
                for m,model in MODELS.items():
                    choice,values=predict(model,obs,a,opts)
                    scores[m]=values
            flows={b:actual(env,b) for b in opts}
            original.append(flows[a])
            for b in opts:
                out=dict(**key,step=k,time=obs.time,arrived=len(obs.orders),order=a.order,task=a.task,
                    eft=a.node,node=b.node,flow=sum(flows[b])/N,gain=(sum(flows[a])-sum(flows[b]))/N,
                    flows=' '.join(map(str,flows[b])),**{m:s[b] for m,s in scores.items()})
                rows.append(dict(**out,**features[b]))
        env.step(a)
    f=completed(env)
    assert all(row==f for row in original)
    return rows


def closed(sc,key):
    results,trace=[],[]
    methods=['EFT',*GROUPS]
    Random(f"{CFG['schedule']}/{key['case']}/{key['load']}").shuffle(methods)
    for method in methods:
        env=Simulator(sc)
        ns=changes=multi=0
        for k in range(4*N):
            start=perf_counter_ns()
            obs=env.observe()
            a=EFT(obs)
            if method=='EFT':
                b=a
                values={a:0.}
            else:
                opts=options(obs,a)
                b,values=predict(MODELS[method],obs,a,opts)
            dt=perf_counter_ns()-start
            ns+=dt
            multi+=len(options(obs,a))>1
            changes+=a!=b
            trace.append(dict(**key,method=method,step=k,time=obs.time,order=b.order,task=b.task,
                         eft=a.node,node=b.node,estimate=values[b],ns=dt))
            env.step(b)
        f=completed(env)
        results.append(dict(**key,method=method,flow=env.mean_flow,changes=changes,multi=multi,
                            ms=ns/1e6/(4*N),flows=' '.join(map(str,f))))
    return results,trace


def joint(sc,key):
    # Retrospective only. No action from this evaluation is applied to a policy.
    from dataclasses import replace
    env=Simulator(sc)
    rng=Random(f"{CFG['audit_seed']}/{key['case']}")
    stride=CFG['audit_stride']
    take={k+rng.randrange(stride) for k in range(0,4*N,stride)}
    rows=[]
    for k in range(4*N):
        obs=env.observe()
        a=EFT(obs)
        if k in take:
            for b in obs.actions():
                # Isolate task choice by restricting which ready tasks FCFS can see.
                view=replace(obs,tasks=tuple(replace(r,ready=None)
                    if r.kind=='C' and r.assigned is None and (r.order,r.task)!=b[:2] else r for r in obs.tasks))
                best=EFT(view)
                assert best[:2]==b[:2]
                f=actual(env,b)
                rows.append(dict(**key,step=k,order=b.order,task=b.task,node=b.node,
                    fixed=int(b[:2]==a[:2]),task_eft=int(b==best),original=int(b==a),flow=sum(f)/N))
        env.step(a)
    completed(env)
    return rows


def initialize(models):
    global MODELS
    MODELS={m:Predictor(spec) for m,spec in models.items()}


def worker(job):
    split,item=job
    key=dict(load=item['load'],case=int(item['case']))
    sc=scene(key['load'],key['case'])
    assert signature(sc)==item['signature']
    if split=='closed':
        return closed(sc,key)
    if split=='joint':
        return joint(sc,key)
    return labels(sc,key,split)


def run(split):
    assert split in ('train','offline','closed','joint')
    if split=='train':
        table=manifest()
        write('inputs',table)
        models={}
    else:
        lock=meta('lock')
        assert lock['source']==digest() and lock['weights']==sha(OUT/'weights.json')
        assert lock['inputs']==sha(OUT/'inputs.csv')
        table=read('inputs')
        models=meta('weights')
        if split=='joint':
            assert not meta('gate')['passed']
    work=[(split,r) for r in table if r['split']==('offline' if split=='joint' else split)]
    with get_context('fork').Pool(CFG['workers'],initializer=initialize,initargs=(models,)) as p:
        parts=list(p.imap(worker,work))
    if split=='closed':
        for n,rows in zip(('closed','actions'),zip(*parts)):
            write(n,list(chain.from_iterable(rows)))
    else:
        rows=list(chain.from_iterable(parts))
        write(split,rows)
        if split=='train':
            samples=[dict(gain=r['gain'],features={k:v for k,v in r.items() if k.startswith(('T_','R_','M_'))})
                    for r in rows if r['node']!=r['eft']]
            models,curve=train(samples,GROUPS,CFG['model'])
            write('curve',curve)
            save('weights',models)
            save('lock',dict(commit=head(),source=digest(),weights=sha(OUT/'weights.json'),
                inputs=sha(OUT/'inputs.csv'),samples=len(samples)))
    print(split,len(work),'episodes',head(),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
