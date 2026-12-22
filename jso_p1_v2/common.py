import csv
import json
import os
from pathlib import Path
import torch
from jso.common import commit, sha, table, dump
from jso_node import experiment as legacy
from jso_p1_v1 import core
from jso_p1_v1.core import scene, signature, base

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text())
OUT=Path(os.environ.get('V2_OUT',ROOT/'records'))
SEED=CFG['seed']
IDS={k:list(range(CFG[k][0],sum(CFG[k]))) for k in ('train','validation','test')}
STEPS=core.SLOTS
BUDGET=base.CFG


def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def check():
    legacy.check()
    for line in (ROOT.parent/'jso_node/SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        assert sha((ROOT.parent/name).read_bytes())==h
    lock=json.loads((OUT/'lock.json').read_text())
    assert CFG==lock['config'] and BUDGET==lock['budget']
    assert lock['inputs']==sha((OUT/'inputs.csv').read_bytes())
    assert SEED==core.SEED and IDS['train']==core.IDS['train']


def prepare():
    assert not (OUT/'lock.json').exists()
    seen={r['signature'] for r in core.read('inputs.csv')}
    with (legacy.ROOT/'records/inputs.csv').open() as f:
        seen.update(r['signature'] for r in csv.DictReader(f))
    for i in (*base.IDS['test'], *range(762001,762017), *range(763001,763033)):
        seen.add(signature(scene(i)))
    rows=[]
    for split,cases in IDS.items():
        for case in cases:
            h=signature(scene(case))
            assert (h in seen)==(split=='train')
            seen.add(h)
            rows.append(dict(split=split,case=case,signature=h))
    assert len({r['signature'] for r in rows})==176
    table(OUT/'inputs.csv',rows)
    dump(OUT/'lock.json',dict(commit=commit(),config=CFG,budget=BUDGET,inputs=sha((OUT/'inputs.csv').read_bytes())))
    check()


def load(m,k=16):
    path=OUT/'models'/f'{m}_{k}.pt'
    meta=json.loads((OUT/f'{m}_freeze.json').read_text())
    assert sha(path.read_bytes())==meta['weights'][str(k)]
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert (m,k,CFG)==(state['method'],state['update'],state['config'])
    with torch.random.fork_rng(devices=[]):
        net=core.Model('C',SEED)
    net.load_state_dict(state['model'])
    return net.eval()


if __name__=='__main__':
    prepare()
