import json
import os
from pathlib import Path
from jso.common import sha,table,dump,commit
from src.concurrency.scenario import generate
from src.phase44.common import signature,CFG as PLANT

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text())
OUT=Path(os.environ.get('P1_V0_OUT',ROOT/'records'))
IDS={k:list(range(start,start+count)) for k,(start,count) in CFG['splits'].items()}
N=CFG['scene']['n']
SLOTS=4*N
K=CFG['scene']['edges']+1
STATIONS=PLANT['stations']


def scene(case):
    return generate(seed=case,**CFG['scene'])


def prepare():
    assert len(set(sum(IDS.values(),[])))==sum(map(len,IDS.values()))
    rows=[]
    for split,ids in IDS.items():
        for case in ids:
            sc=scene(case)
            assert sc.plant.mode=='formal' and sum(t.kind=='C' for o in sc.orders for t in o.tasks)==SLOTS
            rows.append(dict(split=split,case=case,signature=signature(sc)))
    assert len({r['signature'] for r in rows})==len(rows)
    table(OUT/'scenarios.csv',rows)
    files=['src/env/engine.py','src/env/model.py','src/env/audit.py','src/concurrency/scenario.py',
           'src/phase44/common.py','configs/phase44/scenarios.json','src/concurrency/dispatch.py',
           'jso/ppo.py','jso/model.py','jso/configs/paper.json','jso/configs/lock.json','jso/configs/pilot.json']
    dump(OUT/'lock.json',dict(commit=commit(),config=CFG,plant=PLANT,
        manifest=sha((OUT/'scenarios.csv').read_bytes()),
        upstream={f:sha((ROOT.parent/f).read_bytes()) for f in files}))


def check():
    lock=json.loads((OUT/'lock.json').read_text())
    assert CFG==lock['config'] and PLANT==lock['plant']
    assert lock['manifest']==sha((OUT/'scenarios.csv').read_bytes())
    assert all(sha((ROOT.parent/f).read_bytes())==h for f,h in lock['upstream'].items())


if __name__=='__main__':
    prepare()
    check()
