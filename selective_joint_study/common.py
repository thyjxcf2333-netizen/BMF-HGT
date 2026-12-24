import csv, json, gzip, os
from collections import defaultdict
from pathlib import Path
from eft_study.base import sha, head, scene, signature, completed
ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('SJ_OUT',ROOT/'records'))
OUT.mkdir(exist_ok=True,parents=True)
C=json.loads((ROOT/'config.json').read_text())
L=list(C['loads'])
N=C['n']
K=4*N
OLD=ROOT.parent/'joint_study/records'


def load(path):
    p=Path(path)
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:
        return list(csv.DictReader(f))


def read(name):
    return load(OUT/name)


def write(name,rows):
    p=OUT/name
    with (gzip.open if p.suffix=='.gz' else open)(p,'xt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def save(name,obj):
    with (OUT/(name+'.json')).open('x') as f:
        json.dump(obj,f,allow_nan=False,ensure_ascii=False,indent=2)


def meta(name):
    return json.loads((OUT/(name+'.json')).read_text())


def key(r):
    return r['load'],int(r['case']),int(r['step'])


def grouped(rows):
    d=defaultdict(list)
    for r in rows:
        d[key(r)].append(r)
    return d
