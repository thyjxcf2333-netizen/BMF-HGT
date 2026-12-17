"""Aggregate at episode level only. Check pairing before writing comparisons."""
from collections import defaultdict
from statistics import mean
from .common import BASE,ROOT,table,csv

REPORT=ROOT/'reports/phase44'
METRICS=('flow','throughput','ms','peak_mib')

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def group(rows,keys,fields=METRICS):
    buckets=defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in keys)].append(r)
    return [dict(**dict(zip(keys,key)),instances=len(batch),
                 **{k:round(mean(float(r[k]) for r in batch),8) for k in fields})
            for key,batch in sorted(buckets.items())]

def check(rows):
    by=defaultdict(set)
    for r in rows:
        key=(r['n'],r['c'],r['mode'],r['seed'],r['sha'])
        assert r['method'] not in by[key],key
        by[key].add(r['method'])
    assert len(set(map(frozenset,by.values())))==1

def matrix():
    rows=sum([read(BASE/'442'/f'{g}.csv') for g in ('first','focus','stress')],[])
    check(rows)
    for r in rows:
        r['wait_per_task']=float(r['ready_wait'])/int(r['steps'])
    summary=group(rows,('n','c','mode','method'),METRICS+('wait_per_task','active'))
    table(REPORT/'matrix.csv',summary)
    for r in summary:
        if r['n']=='1000' and r['method']=='top2':
            print(r['mode'],r['c'],r['instances'],r['flow'],r['wait_per_task'])
    for n in [100,300,600,1000,2000]:
        print(n,[(m,round(mean(float(r['flow']) for r in rows if int(r['n'])==n and r['method']==m
                   and int(r['seed']) not in range(442006,442011)),4)) for m in ('short','top2')])
    print('pairs won',sum(float(r['flow'])<float(s['flow']) for r,s in zip(rows[1::2],rows[::2])))

if __name__=='__main__':
    matrix()
