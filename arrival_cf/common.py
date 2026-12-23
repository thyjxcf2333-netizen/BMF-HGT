"""Frozen data split and a historical ledger constructed only from the development batch."""
import csv
import json
from dataclasses import asdict,replace
from pathlib import Path
import os
from random import Random
from eft_study.base import EFT,scene,signature,sha,head,table,completed,Simulator,ROOT as EFT_ROOT
from src.env import Order,Task

ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('ARRIVAL_OUT',ROOT/'records'))
CFG=json.loads((ROOT/'config.json').read_text())
N=CFG['orders']
LOADS=list(CFG['loads'])
IDS={s:list(range(CFG[s][0],sum(CFG[s]))) for s in ('development','freeze','test')}
K=N*CFG['tasks']


def save(name,obj):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(name+'.json')).open('x') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2)


def meta(name):
    return json.loads((OUT/(name+'.json')).read_text())


def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def deserialize(d):
    return Order(d['id'],d['arrival'],d['station'],tuple(
        Task(**{**x,'parents':tuple(x['parents']),'edges':None if x['edges'] is None else tuple(x['edges'])})
        for x in d['tasks']))


def bank():
    frozen=meta('development')
    assert set(int(i) for i in frozen['orders'][LOADS[0]])==set(IDS['development'])
    return {l:{int(i):tuple(deserialize(o) for o in orders) for i,orders in data.items()}
            for l,data in frozen['orders'].items()}


def check():
    record=meta('manifest')
    assert CFG==record['config']
    for f,h in record['upstream'].items():
        assert sha(ROOT.parent/f)==h
    for f,h in record['data'].items():
        assert sha(OUT/f)==h


def prepare():
    assert not (OUT/'manifest.json').exists()
    eft=json.loads((EFT_ROOT/'config.json').read_text())
    assert all(CFG[k]==eft[k] for k in ('loads','orders','edges'))
    files=['src/env/engine.py','src/env/model.py','src/env/audit.py','src/concurrency/scenario.py',
           'src/concurrency/dispatch.py','src/phase44/common.py','configs/phase44/scenarios.json',
           'eft_study/base.py','eft_study/config.json','eft_study/README.md','reports/action_value/README.md']
    known=set()
    for f in ['jso_p1_v0/records/scenarios','jso_p1_v1/records/inputs','jso_node/records/inputs',
              'jso_p1_v2/records/inputs','eft_study/records/inputs']:
        with (ROOT.parent/(f+'.csv')).open() as stream:
            known.update(r['signature'] for r in csv.DictReader(stream))
    for start,n in [(551001,32),(552001,16),(553001,16),(561001,6),(562001,24),(563001,12),
                    (762001,16),(763001,32)]:
        known.update(signature(scene('reference',i)) for i in range(start,start+n))
    manifest=[]
    history={l:{} for l in LOADS}
    avg={}
    ledger=[]
    rng=Random(CFG['order_rng'])
    for split,cases in IDS.items():
        for case in cases:
            anchor=scene('reference',case)
            for load in LOADS:
                sc=scene(load,case)
                assert sc.plant==anchor.plant and sc.scale==anchor.scale
                assert tuple(replace(o,arrival=x.arrival) for o,x in zip(sc.orders,anchor.orders))==anchor.orders
                h=signature(sc)
                assert h not in known
                known.add(h)
                manifest.append(dict(split=split,case=case,load=load,signature=h,nonce=rng.getrandbits(64)))
                if split=='development':
                    env=Simulator(sc)
                    while not env.done:
                        env.step(EFT(env.observe()))
                    flows=completed(env)
                    history[load][case]=[asdict(o) for o in sorted(env.observe().orders,key=lambda o:(o.arrival,o.id))]
                    ledger.append(dict(load=load,case=case,mean_flow=env.mean_flow,flows=' '.join(map(str,flows))))
    for l in LOADS:
        avg[l]=sum(r['mean_flow'] for r in ledger if r['load']==l)/len(IDS['development'])
    table(OUT/'inputs.csv',manifest)
    table(OUT/'development.csv',ledger)
    save('development',dict(orders=history,mean=avg))
    save('manifest',dict(commit=head(),config=CFG,upstream={f:sha(ROOT.parent/f) for f in files},
         data={f:sha(OUT/f) for f in ('inputs.csv','development.csv','development.json')}))
    check()


if __name__=='__main__':
    prepare()
