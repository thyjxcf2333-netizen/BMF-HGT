from .common import *
from src.env import Order,Task,Plant,CPU,Scenario
from src.env.engine import Action
from arrival_cf.experiment import actual
from dataclasses import replace


def manual():
    # Two tasks on a single CPU, arrival 0 and 1, lengths 3 and 2.
    sc=Scenario(Plant((CPU(),),(),1),tuple(Order(i,i,0,(Task('C',w),)) for i,w in enumerate((3,2))))
    env=Simulator(sc)
    assert list(env.observe().actions())==[(0,0,0)]
    obs,reward,done=env.step((0,0,0))
    assert not done and obs.time==3 and reward==-5 and list(obs.actions())==[(1,0,0)]
    obs,reward,done=env.step((1,0,0))
    assert done and obs.time==5 and reward==-2 and env.mean_flow==3.5
    assert env.flow_times=={0:3,1:4}
    for load in LOADS:
        sc=scene(load,CFG['dev'][0])
        obs=Simulator(sc).observe()
        hidden=tuple(o if o.arrival<=obs.time else replace(o,arrival=o.arrival+20,
            tasks=tuple(replace(t,work=t.work+5) for t in o.tasks)) for o in sc.orders)
        assert probe(obs)==probe(Simulator(replace(sc,orders=hidden,scale=())).observe())


def validate(item):
    l,i,groups=item
    env=Simulator(scene(l,i))
    rows=[]
    for k in range(K):
        obs=env.observe()
        independent(obs)
        a,s=sets(obs)
        if k in groups:
            raw=groups[k]
            assert len(raw)==len(s['J'])
            costs={}
            for r in raw:
                b=Action(*(int(r[z]) for z in ('order','task','node')))
                assert b in s['J'] and (b==a)==bool(int(r['original']))
                assert (b in s['T'])==bool(int(r['task_eft'])) and (b in s['N'])==bool(int(r['fixed']))
                f=actual(env,b)
                costs[b]=sum(f)/N
                assert costs[b]==float(r['flow'])
            assert set(costs)==s['J']
            best={m:min(costs[b] for b in g) for m,g in s.items()}
            rows.append(dict(load=l,case=i,step=k,n=len(costs),extra=len(s['J']-s['U']),
                   A=best['R']-best['N'],B=best['R']-best['T'],C=best['R']-best['J'],D=best['U']-best['J']))
        env.step(a)
    completed(env)
    return rows


def main():
    start=time.monotonic()
    manual()
    known=set()
    for p in ('decision_info/records/inputs','arrival_cf/records/inputs','eft_study/records/inputs',
              'jso_p1_v0/records/scenarios','jso_p1_v1/records/inputs','jso_p1_v2/records/inputs','jso_node/records/inputs'):
        known.update(r['signature'] for r in read(str(ROOT.parent/(p+'.csv'))))
    manifest=[]
    for split in ('dev','freeze','test','closed'):
        for i in ids(split):
            sc=scene(LOADS[0],i)
            for l in LOADS:
                x=scene(l,i)
                sig=signature(x)
                assert sig not in known and x.scale==sc.scale and x.plant==sc.plant
                assert len(x.orders)==N and len(x.plant.edge)==CFG['edges']
                assert tuple(replace(o,arrival=t.arrival) for o,t in zip(x.orders,sc.orders))==sc.orders
                known.add(sig)
                manifest.append(dict(split=split,load=l,case=i,signature=sig))
    old=ROOT.parent/'decision_info/records'
    jobs=defaultdict(dict)
    for (l,i,k),g in group(read(str(old/'joint.csv.gz'))).items():
        jobs[l,i][k]=g
    with get_context('fork').Pool(CFG['workers']) as pool:
        rows=sum(pool.map(validate,[(l,i,d) for (l,i),d in jobs.items()]),[])
    historical=group(read(str(old/'opportunities.csv')))
    for r in rows:
        x,=historical[r['load'],r['case'],r['step']]
        for k,f in zip('ABCD',('node','task','joint','complement')):
            assert r[k]==float(x[f])
    assert len(rows)==768 and sum(r['n'] for r in rows)==1986 and sum(r['D']>0 for r in rows)==43
    write('inputs.csv',manifest)
    write('historical.csv',rows)
    summary=dict(commit=head(),digests=snapshot(),inputs=sha(OUT/'inputs.csv'),steps=len(jobs)*K+
        sum((K-r['step'])*r['n'] for r in rows),seconds=time.monotonic()-start,python=platform.python_version(),
        cpu=next(s.strip() for s in open('/proc/cpuinfo') if s.startswith('model name')))
    save('preflight',summary)
    print('E10 passed',len(manifest),'new scenarios',len(rows),'old states',summary['steps'],'steps')
if __name__=='__main__':
    main()
