"""Post-test descriptive audit of recorded decisions, no alternative simulated actions."""
from collections import defaultdict
import json
from src.env import Simulator,Action
from jso_node.experiment import checked_flows
from .common import IDS,OUT,read,scene,table,core


def describe():
    saved={(int(r['case']),int(r['step'])):r for r in read('steps') if r['method']=='B'}
    data=[]
    for case in IDS['test']:
        log=json.loads((OUT/'test'/f'{case}_B.json').read_text())
        env=Simulator(scene(case))
        for step,(t,action,_,reward) in enumerate(log['events']):
            obs=env.observe()
            a=Action(*action)
            s=saved[case,step]
            assert t==obs.time
            order=next(o for o in obs.orders if o.id==a.order)
            local=obs.plant.local[order.station]
            pending=sum(r.kind=='C' and r.assigned is not None and r.start is None
                        and r.resource==core.STATIONS+1 for r in obs.tasks)
            if int(s['code']) in (5,7):
                data.append(dict(case=case,step=step,work=s['work'],speed=local.speed,task=a.task,
                                 mask=s['code'],waiting_fast=pending,fast=int(s['role']=='2'),
                                 gap=float(s['p2'])-float(s['p0'])))
            assert env.step(a)[1]==reward
        assert checked_flows(env)==log['flows']
    table(OUT/'choices.csv',data)
    summary=[]
    for fields in [('speed','work'),('speed','work','waiting_fast'),('speed','work','mask','task','waiting_fast')]:
        g=defaultdict(list)
        for r in data:
            g[tuple(r[k] for k in fields)].append(r)
        for key,rows in sorted(g.items()):
            batch=dict.fromkeys(['speed','work','mask','task','waiting_fast'],'all')
            batch.update(zip(fields,key))
            summary.append(dict(**batch,n=len(rows),fast=sum(r['fast'] for r in rows)))
    table(OUT/'choice_groups.csv',summary)


if __name__=='__main__':
    describe()
