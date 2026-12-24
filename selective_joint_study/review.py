"""No simulation calls. Audit raw event tables and reconstruct the exact contrasts."""
import sys
from statistics import median
from .common import *
from .analysis import compute
from joint_study.traces import parse,verify_row


def audit(split):
    states=read(split+'_states.csv')
    events=grouped(read(split+'_events.csv.gz'))
    eps=read(split+'_episodes.csv')
    actions=read(split+'_actions.csv.gz')
    inputs=read('inputs.csv')
    scenes={(r['load'],int(r['case'])):scene(r['load'],int(r['case'])) for r in inputs if r['split']==split}
    assert len(eps)==3*len(scenes) and len(actions)==K*len(eps) and len(states)==K*len(scenes)
    assert len(grouped(states))==len(states)
    closed=defaultdict(list)
    for r in actions:
        closed[r['load'],int(r['case']),r['method']].append(r)
    for r in eps:
        i=r['load'],int(r['case'])
        sc=scenes[i]
        verify_row(sc,r)
        a=closed[i+(r['method'],)]
        assert [int(x['step']) for x in a]==list(range(K))
        assert sum(int(x['reward']) for x in a)==-N*float(r['flow'])
        assert sum(int(x['sim_steps']) for x in a)==int(r['steps'])
        assert sum(int(x['called']) for x in a)==int(r['calls'])
        assert abs(sum(int(x['ns']) for x in a)/1e6/K-float(r['ms']))<1e-12
        trace=parse(r)
        for x in a:
            o,t,j=map(int,x['chosen'].split('.'))
            ts=trace[o*7+t]
            assert (ts[1],ts[2])==(int(x['time']),j)
            seen=[v.arrival for v in sc.orders if v.arrival<=int(x['time'])]
            gate=sum(v<min(seen)+C['window'] for v in seen)>=C['dense'] and int(x['time'])-max(seen)>=C['quiet']
            fire=r['method']=='J' or r['method']=='S' and gate
            assert fire==bool(int(x['enabled']))
            assert int(x['branches'])==(int(x['legal']) if fire and int(x['legal'])>1 else 0)
            if not int(x['called']):
                assert x['base']==x['chosen']
    alerts=[]
    candidates=0
    for r in states:
        l,i,k=key(r)
        a=closed[l,i,'R'][k]
        assert (a['time'],a['base'],a['legal'])==(r['time'],r['base'],r['legal'])
        if not int(r['extra']):
            assert not any(float(r[p]) for p in ('D','alarm','forecast','net','steps'))
            continue
        g=events[key(r)]
        candidates+=len(g)
        assert len(g)==int(r['legal'])
        real={}
        p={}
        by={}
        union=set()
        for b in g:
            verify_row(scenes[l,i],dict(b,real_sum=b['total']))
            v=b['action']
            real[v]=int(b['total'])
            p[v]=int(b['predicted'])
            by[v]=b
            if int(b['in_U']):
                union.add(v)
        assert len(real)-len(union)==int(r['extra'])
        j,u=r['J'],r['U']
        assert p[u]==min(p[b] for b in union) and p[j]==min(p.values())
        assert N*float(r['D'])==min(real[b] for b in union)-min(real.values())
        assert float(r['forecast'])*N==p[u]-p[j]
        assert N*float(r['net'])==real[u]-real[j]
        assert (j!=u)==bool(int(r['alarm']))==(p[u]>p[j])
        if j!=u:
            visible={o.id for o in scenes[l,i].orders if o.arrival<=int(r['time'])}
            assert len(visible)==int(r['arrived'])
            f=[int(x)-int(y) for x,y in zip(by[u]['flows'].split(),by[j]['flows'].split(),strict=True)]
            assert sum(f[h] for h in visible)/len(visible)==float(r['fixed_with'])
            if len(visible)<N:
                z=[]
                for b in (u,j):
                    vals=dict(tuple(map(int,v.split(':'))) for v in by[b]['without_flows'].split())
                    assert set(vals)==visible
                    z.append(sum(vals.values()))
                assert (z[0]-z[1])/len(visible)==float(r['fixed_without'])
            assert float(r['fixed_with'])-float(r['fixed_without'])==float(r['future_effect'])
            x,y=parse(by[u]),parse(by[j])
            oid,t,node=map(int,j.split('.'))
            order=7*oid+t
            def wait(rows):
                return sum(v[4]-v[3] for h,v in enumerate(rows) if h%7 in (0,1,4,5))
            def releases(tasks):
                return sum(v[0]!=w[0] for h,(v,w) in enumerate(zip(x,y)) if h%7 in tasks)
            alerts.append(dict(**r,completed_U=x[order][-1],completed_J=y[order][-1],
                               wait_U=wait(x),wait_J=wait(y),manufacture=releases((2,6)),logistics=releases((3,)),
                               own=f[oid],others=sum(f)-f[oid],deltas=' '.join(map(str,f))))
    print('checked states, candidate branches, interventions, episodes, decisions',
          len(states),candidates,len(alerts),len(eps),len(actions))
    examples=[]
    for sign in (1,-1,0):
        sub=[r for r in alerts if (float(r['net'])>0)-(float(r['net'])<0)==sign]
        focus=[r for r in sub if int(r['target'])] or sub
        if focus:
            mid=median(float(r['net']) for r in focus)
            examples.append(min(focus,key=lambda r:abs(float(r['net'])-mid)))
    return alerts,examples


def compare(name,rows):
    assert read(name)==[{k:str(x) for k,x in r.items()} for r in rows],name


if __name__=='__main__':
    mode=sys.argv[1]
    split='pilot' if mode=='pilot' else 'test'
    alerts,examples=audit(split)
    if mode=='export':
        write('alerts.csv',alerts)
        write('examples.csv',examples)
    if mode=='verify':
        compare('alerts.csv',alerts)
        compare('examples.csv',examples)
        tables,gates=compute(split)
        for name,rows in tables.items():
            compare(name+'.csv',rows)
        assert gates==meta('gate')['numeric']
        print('All archived metrics, bounds, checks and examples reproduced.')
