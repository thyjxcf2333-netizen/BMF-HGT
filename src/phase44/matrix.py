"""Paired shortest and full rule Top-2 on the complete design."""
import argparse
from multiprocessing import Pool
from time import perf_counter
from .common import *
from src.env import rollout

def parity():
    for c in CFG['levels']:
        for mode in CFG['modes']:
            sc=scene(100 if mode=='A' else 300,c,mode,441999)
            ref,act=Simulator(sc),Active(sc)
            step=0
            while not act.done:
                o,x=ref.observe(),act.observe()
                assert tuple(o.actions())==tuple(x.actions())
                a=shortest(o)
                if step%97==0:
                    tests=pool(x)[:2]
                    best=min(tests,key=lambda t:(rollout(o,t)[0],t))
                    assert best==choose(x,tests)
                    a=best
                assert ref.step(a)[1:]==act.step(a)[1:]
                step+=1
            act.check()
            assert ref.observe()==act.observe() and ref.mean_flow==act.mean_flow
            print('parity',c,mode,step,flush=True)

def run(job):
    key,method,folder=job
    n,c,m,s=key
    path=folder/f'{n}_{c}_{m}_{s}_{method}.json'
    if path.exists():
        return json.loads(path.read_text())['row']
    sc=scene(*key)
    env=Active(sc)
    actions=[];elapsed=0.
    q=multi=0
    while not env.done:
        t=perf_counter()
        x=env.observe()
        opts=pool(x)
        a=opts[0] if method=='short' else choose(x,opts[:2])
        elapsed+=perf_counter()-t
        q+=len(x.orders)
        multi+=len(opts)>1
        _,r,_=env.step(a)
        actions.append([x.time,*a,r])
    row=summary(sc,key,method,env,elapsed,len(actions))
    traces=env.observe().tasks
    row.update(active=q/len(actions),multi=multi,queue=sum(r.kind=='C' and r.start>r.uploaded for r in traces),
               queue_ticks=sum(r.start-r.uploaded for r in traces if r.kind=='C'),
               ready_wait=sum(r.assigned-r.ready for r in traces if r.kind=='C'))
    save(path,dict(row=row,actions=actions,flow_times=env.flow_times))
    return row

def execute(group,workers):
    out=metadata(442,group)
    folder=out/group
    jobs=[(key,m,folder) for key in cases(group) for m in ('short','top2')]
    start=perf_counter()
    with Pool(workers,maxtasksperchild=1) as workers:
        rows=[]
        for r in workers.imap_unordered(run,sorted(jobs,key=lambda j:-j[0][0])):
            rows.append(r)
            if len(rows)%10==0 or len(rows)==len(jobs):
                print(group,len(rows),len(jobs),round(perf_counter()-start,2),flush=True)
    for key in cases(group):
        pair=[r for r in rows if tuple(r[k] for k in ('n','c','mode','seed'))==key]
        assert len(pair)==2 and pair[0]['sha']==pair[1]['sha']
    table(out/f'{group}.csv',sorted(rows,key=lambda r:tuple(r.values())[:5]))

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('group',choices=['first','focus','stress','parity'])
    arg.add_argument('--workers',type=int,default=16)
    args=arg.parse_args()
    if args.group=='parity':
        parity()
    else:
        execute(args.group,args.workers)
