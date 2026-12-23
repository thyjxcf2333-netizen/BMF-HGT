import csv,json,gzip,os,sys,time,platform
from pathlib import Path
from multiprocessing import get_context
from random import Random
from collections import defaultdict
from eft_study.base import scene,signature,head,sha,Simulator,EFT,completed
from .core import sets,independent,probe,choose
ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('JOINT_OUT',ROOT/'records'))
CFG=json.loads((ROOT/'config.json').read_text())
LOADS=CFG['loads']
N=CFG['orders']
K=N*4
OUT.mkdir(exist_ok=True,parents=True)


def write(name,rows):
    path=OUT/name
    op=gzip.open if name.endswith('.gz') else open
    with op(path,'xt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read(name):
    path=OUT/name
    op=gzip.open if name.endswith('.gz') else open
    with op(path,'rt') as f:
        return list(csv.DictReader(f))


def save(name,obj):
    with (OUT/(name+'.json')).open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def meta(name):
    return json.loads((OUT/(name+'.json')).read_text())


def ids(split):
    start,n=CFG[split]
    return range(start,start+n)


def snapshot():
    paths=['src/env/engine.py','src/env/model.py','src/env/audit.py','src/concurrency/dispatch.py',
           'src/concurrency/scenario.py','src/phase44/common.py','configs/phase44/scenarios.json',
           'eft_study/base.py','eft_study/config.json','decision_info/records/joint.csv.gz',
           'decision_info/records/opportunities.csv']
    paths+=['joint_study/'+s for s in ['config.json','protocol.md','common.py','core.py','preflight.py']]
    return {f:sha(ROOT.parent/f) for f in paths}


def verify():
    assert meta('preflight')['digests']==snapshot()
    assert meta('preflight')['inputs']==sha(OUT/'inputs.csv')


def group(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['load'],int(r['case']),int(r['step'])].append(r)
    return groups
