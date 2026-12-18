"""Rebuild the full exogenous input and replay every saved large-scale action."""
from multiprocessing import Pool
from .common import *
from .aggregate import read

def replay(job):
    folder,row=job
    n,c,m,s=int(row['n']),row['c'],row['mode'],int(row['seed'])
    method=row['method']
    rec=json.loads((folder/f'{n}_{c}_{m}_{s}_{method}.json').read_text())
    sc=scene(n,c,m,s)
    assert signature(sc)==row['sha']
    env=Active(sc)
    for step in rec['actions']:
        t,j,p,k,reward=step[:5]
        assert env.time==t
        _,actual,_=env.step((j,p,k))  # original P1 step checks feasibility
        assert actual==reward
    env.check()  # full P1 task timing, compatibility, precedence, capacity
    assert {int(k):v for k,v in rec['flow_times'].items()}==env.flow_times
    assert env.mean_flow==float(row['flow'])
    assert n/(env.time-min(o.arrival for o in sc.orders))==float(row['throughput'])
    return len(rec['actions']),len(env.observe().tasks),n

if __name__=='__main__':
    jobs=[]
    for stage,groups in [('442',['first','focus','stress']),('448',['large','stress','mechanism'])]:
        for name in groups:
            folder=BASE/stage
            jobs.extend((folder/name,r) for r in read(folder/f'{name}.csv'))
    assert len(jobs)==1904
    jobs.sort(key=lambda j:-int(j[1]['n']))
    with Pool(16) as workers:
        totals=[0,0,0]
        for i,row in enumerate(workers.imap_unordered(replay,jobs),1):
            totals=[x+y for x,y in zip(totals,row)]
            if i%100==0 or i==len(jobs):
                print(i,'episodes checked, decisions / tasks / orders',*totals,flush=True)
    assert totals[0]==4208000
