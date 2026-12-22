"""Offline access to hidden realization only for branch labels after the action."""
import csv
import json
import sys
from dataclasses import replace
from statistics import mean
from collections import defaultdict
from multiprocessing import get_context
from copy import deepcopy
from .base import (ROOT,OUT,CFG,LOADS,IDS,K,N,Simulator,EFT,features,options,
                   signature,table,completed,head,sha,scene,check,save,meta)


def reuse():
    path=ROOT.parent/'jso_node/records/interventions.csv'
    old=defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            if r['suffix']!='eft':
                continue
            q={j:float(r['flow'+j]) for j in r['mask']}
            loss=q[r['eft']]-min(q.values())
            assert loss==float(r['eft_loss'])
            old[r['load']].append(loss)
    table(OUT/'history.csv',[dict(load=l,n=len(v),failures=sum(x>0 for x in v),
           mean_loss=mean(v),source=sha(path)) for l,v in old.items()])


def prepare():
    frozen={}
    for name in ('jso_p1_v0','jso_p1_v1','jso_p1_v2','jso_node'):
        path=ROOT.parent/name/'SHA256SUMS'
        for row in path.read_text().splitlines():
            h,f=row.split('  ',1)
            assert sha(ROOT.parent/f)==h
        frozen[name+'/SHA256SUMS']=sha(path)
    for f in ('src/env/engine.py','src/env/model.py','src/env/audit.py','src/concurrency/dispatch.py',
              'src/concurrency/scenario.py','configs/phase44/scenarios.json','src/phase44/common.py',
              'jso_node/records/interventions.csv'):
        frozen[f]=sha(ROOT.parent/f)
    assert CFG['loads']==json.loads((ROOT.parent/'jso_node/config.json').read_text())['loads']
    seen=set()
    for name in ('jso_p1_v0/records/scenarios','jso_p1_v1/records/inputs','jso_p1_v2/records/inputs','jso_node/records/inputs'):
        with (ROOT.parent/(name+'.csv')).open() as f:
            seen.update(r['signature'] for r in csv.DictReader(f))
    rows=[]
    for split,cases in IDS.items():
        for c in cases:
            ref=scene('reference',c)
            for load in LOADS:
                sc=scene(load,c)
                assert ref.scale==sc.scale and sc.plant==ref.plant
                assert tuple(replace(o,arrival=r.arrival) for o,r in zip(sc.orders,ref.orders))==ref.orders
                h=signature(sc)
                assert h not in seen
                seen.add(h)
                rows.append(dict(split=split,case=c,load=load,signature=h))
    table(OUT/'inputs.csv',rows)
    save('lock',dict(commit=head(),inputs=sha(OUT/'inputs.csv'),frozen=frozen,config=CFG))
    reuse()


def outcome(env,a):
    branch=deepcopy(env)
    branch.step(a)
    while not branch.done:
        branch.step(EFT(branch.observe()))
    flows=completed(branch)
    return flows


def run(job):
    load,case=job
    sc=scene(load,case)
    env=Simulator(sc)
    data,raw,history=[],[],[]
    for step in range(K):
        obs=env.observe()
        a=EFT(obs)
        opts=options(obs,a)
        key=dict(load=load,case=case,step=step)
        if len(opts)>1:
            x=features(obs,a,opts)
            values={b:outcome(env,b) for b in opts}
            assert obs==env.observe()
            best=min(opts,key=lambda b:(sum(values[b]),b!=a,b.node))
            loss=(sum(values[a])-sum(values[best]))/N
            own=values[a][a.order]-values[best][a.order]
            data.append(dict(**key,time=obs.time,order=a.order,node=a.node,**x,
                      best=best.node,flow=sum(values[a])/N,min_flow=sum(values[best])/N,
                      loss=loss,fail=int(loss>0),own=own,other=int(loss*N)-own))
            for b,f in values.items():
                raw.append(dict(**key,node=b.node,default=int(b==a),flow=sum(f)/N,
                                flows=' '.join(map(str,f))))
        _,r,_=env.step(a)
        history.append(dict(**key,time=obs.time,order=a.order,task=a.task,node=a.node,reward=r))
    f=completed(env)
    assert all(r['flows']==' '.join(map(str,f)) for r in raw if r['default'])
    return data,raw,history


if __name__=='__main__':
    split=sys.argv[1]
    assert split in IDS
    if split=='dev':
        assert not (OUT/'lock.json').exists()
        prepare()
    else:
        assert meta('freeze')['config']==CFG
    check()
    save(split+'_run',dict(commit=head(),split=split))
    jobs=[(l,c) for l in LOADS for c in IDS[split]]
    sets=[[],[],[]]
    with get_context('fork').Pool(CFG['workers']) as pool:
        for result in pool.imap(run,jobs):
            for dest,part in zip(sets,result):
                dest.extend(part)
    for data,name in zip(sets,['labels','branches','history']):
        table(OUT/f'{split}_{name}.csv',data)
        print(split,name,len(data))
