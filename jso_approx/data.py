"""Content groups, independent holdouts and deterministic SI conversion."""
import csv
import json
import os
from dataclasses import replace
from pathlib import Path
from random import Random
from zipfile import ZipFile
from jso.common import sha,table,dump,commit
from jso.dag import Instance, L, P, C
from jso_audit.reference import parse
from jso_audit.crosscheck import convert
from jso_audit.shared import REF


ROOT=Path(__file__).parent
CFG=json.loads((ROOT/'config.json').read_text())
OUT=Path(os.getenv('APPROX_OUT',ROOT/'records'))


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def fingerprint(graph):
    # Conservative with tied weights: potential collisions are grouped, never split.
    labels,pred,_=graph
    edges=sorted((labels[j],labels[i]) for i,parents in enumerate(pred) for j in set(parents))
    return sha(json.dumps([sorted(labels),edges],separators=(',',':')).encode())


def salt(key,h):
    return sha(f"{CFG[key]}:{h}".encode())


def mapped(g,h):
    base=convert(g)
    n=len(base.tasks)
    seed=int(salt('local_seed',h)[:15],16)
    forced=set(Random(seed).sample(range(n),int(n*L['forced_fraction']+.5)))
    return Instance(1,1,tuple(replace(t,local=j in forced) for j,t in enumerate(base.tasks)),seed)


def source(n,i,test=False):
    folder=f"offload_random{n}"+('_test' if test else '')
    return f"RLTaskOffloading-{CFG['source_commit']}/rltaskoffloading/offloading_data/{folder}/random.{n}.{i}.gv"


def prepare():
    assert sha(REF.read_bytes())==CFG['zip_sha256']
    OUT.mkdir(exist_ok=True,parents=True)
    manifest=[]
    counts=[]
    seen=set()
    with ZipFile(REF) as z:
        for n in CFG['sizes']:
            groups={}
            excluded=set()
            for test in (True,False):
                for i in range(100 if test else 1000):
                    data=z.read(source(n,i,test))
                    g=parse(data,n)
                    key=fingerprint(g)
                    if test:
                        excluded.add(key)
                    groups.setdefault(key,[]).append((i,test,sha(data)))
            keys=sorted(groups.keys()-excluded,key=lambda h:salt('split_seed',h))
            a=CFG['test_per_size']
            b=a+CFG['validation_per_size']
            assert len(keys)-b>=352
            counts.append(dict(n=n,files=1100,unique=len(groups),quarantine=len(excluded),
                               duplicates=1100-len(groups),train=len(keys)-b,validation=b-a,test=a))
            for k,h in enumerate(keys+sorted(excluded)):
                assert h not in seen
                seen.add(h)
                i,test,digest=groups[h][0]
                split='quarantine' if test else ('test' if k<a else 'validation' if k<b else 'train')
                ins=mapped(parse(z.read(source(n,i,test)),n),h)
                manifest.append(dict(n=n,split=split,index=i,digest=digest,h=h,
                    copies='|'.join(('old' if t else 'pool')+str(j) for j,t,_ in groups[h]),
                    forced='|'.join(str(j+1) for j,x in enumerate(ins.tasks) if x.local),
                    instance_sha256=sha(ins.encode().encode())))
    table(OUT/'manifest.csv',manifest)
    table(OUT/'counts.csv',counts)
    print(counts)
    dump(OUT/'input_lock.json',dict(commit=commit(),settings=CFG,paper=P,pilot=C,lock=L,
          manifest_sha256=sha((OUT/'manifest.csv').read_bytes())))


def cases(n,split,count=None):
    assert split in ('train','validation','test')
    lock=json.loads((OUT/'input_lock.json').read_text())
    assert lock['manifest_sha256']==sha((OUT/'manifest.csv').read_bytes())
    assert (CFG,P,L,C)==(lock['settings'],lock['paper'],lock['lock'],lock['pilot'])
    items=[r for r in read('manifest.csv') if int(r['n'])==n and r['split']==split]
    items.sort(key=lambda r:salt('train_order_seed',r['h']))
    with ZipFile(REF) as z:
        for r in items[:count]:
            data=z.read(source(n,int(r['index'])))
            assert sha(data)==r['digest']
            g=parse(data,n)
            assert fingerprint(g)==r['h']
            ins=mapped(g,r['h'])
            assert sha(ins.encode().encode())==r['instance_sha256']
            yield r['h'],ins


if __name__=='__main__':
    prepare()
