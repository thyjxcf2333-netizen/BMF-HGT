"""Feature blocks consume only an immutable P1 Observation and legal actions."""
from collections import defaultdict

def competition(obs,orders,a,opts):
    q=defaultdict(list)
    rivals=defaultdict(list)
    busy=set()
    for r in obs.tasks:
        if r.kind!='C' or r.done is not None:
            continue
        o=orders[r.order]
        t=o.tasks[r.task]
        if r.assigned is None:
            if r.ready is not None and (r.order,r.task)!=a[:2]:
                for n in obs.plant.nodes(o,t):
                    rivals[n].append((o.id,t))
        elif r.start is None:
            u,w,_=obs.plant.timing(t,r.resource)
            q[r.resource].append((r.assigned+u,o.id,r.task,w))
        elif r.end is None:
            busy.add(r.resource)
    result={}
    job=orders[a.order].tasks[a.task]
    for b in opts:
        n=b.node
        u,w,d=obs.plant.timing(job,n)
        clock=obs.time
        for t,j,i,length in sorted(q[n]):
            if (t,j,i)>=(obs.time+u,b.order,b.task):
                break
            clock=max(clock,t)+length
        wait=max(clock-obs.time-u,0)
        loads=[obs.plant.timing(task,n)[1] for _,task in rivals[n]]
        result[b]=dict(pending=len(q[n]),queued=sum(t[-1] for t in q[n]),wait=wait,
                       eft=u+w+d+wait,rivals=len(loads),work=sum(loads),
                       others=sum(j!=b.order for j,_ in rivals[n]),
                       busy_edges=sum(j>=len(obs.plant.local) for j in busy),
                       busy=len(busy),exclusive=sum(sum(m not in busy for m in obs.plant.nodes(orders[j],t))==1
                                                 for j,t in rivals[n]))
    assert min(opts,key=lambda b:(result[b]['eft'],b.node))==a
    return result


def production(obs,orders,a,opts):
    # Nominal remaining durations in ticks relative to now. No actual service multipliers.
    plant=obs.plant
    traces={(r.order,r.task):r for r in obs.tasks}
    backlog=defaultdict(int)
    at=orders[a.order].station
    machine_wait=machine_busy=manufactured=own=travel=agv=active=0
    for r in obs.tasks:
        if r.kind=='C':
            continue
        o=orders[r.order]
        if r.done is not None:
            manufactured+=int(r.kind=='M')
            own+=int(r.kind=='M' and r.order==a.order)
            travel+=int(r.kind=='L')
        elif r.ready is not None:
            running=r.start is not None
            if r.kind=='M':
                machine_busy+=int(running and o.station==at)
                machine_wait+=int(not running and o.station==at)
                backlog[o.station]+=max(1,o.tasks[r.task].work-(obs.time-r.start if running else 0))
            else:
                agv+=1
    releases=[]
    for o in orders.values():
        if traces[o.id,len(o.tasks)-1].done is not None:
            continue
        active+=1
        end=[]
        for i,t in enumerate(o.tasks):
            r=traces[o.id,i]
            ready=max((end[p] for p in t.parents),default=0)
            if r.done is not None:
                eta=0
            elif r.start is not None:
                _,w,d=plant.timing(t,r.resource)
                eta=(max(1,r.start+w-obs.time)+d if r.end is None else max(1,r.end+d-obs.time))
            elif t.kind=='C' and r.assigned is not None:
                u,w,d=plant.timing(t,r.resource)
                eta=max(0,r.assigned+u-obs.time)+w+d
            elif t.kind=='C':
                nodes=tuple(plant.nodes(o,t))
                eta=ready+min(sum(plant.timing(t,n)) for n in nodes)
                if r.ready is None:
                    releases.append((ready,o.id,nodes))
            elif t.kind=='M':
                eta=(backlog[o.station] if r.ready is not None else max(ready,backlog[o.station])+t.work)
            else:
                eta=ready+t.work
            end.append(eta)
    result={}
    for b in opts:
        relevant=[r for r,j,nodes in releases if b.node in nodes and j!=a.order]
        u,w,_=plant.timing(orders[b.order].tasks[b.task],b.node)
        result[b]=dict(manufactured=manufactured,own=own,travel=travel,agv=agv,
            machine_busy=machine_busy,machine_wait=machine_wait,backlog=backlog[at],active=active,
            next_own=min((r for r,j,_ in releases if j==a.order),default=32),
            next_any=min((r for r,_,_ in releases),default=32),upcoming=len(relevant),
            first=min(relevant,default=32),soon=sum(r<=4 for r in relevant),
            later=sum(r<=8 for r in relevant),overlap=sum(u<=r<u+w for r in relevant))
    return result


def blocks(obs,a,opts,mask):
    orders={o.id:o for o in obs.orders}
    t=orders[a.order].tasks[a.task]
    obj={}
    for b in opts:
        u,w,d=obs.plant.timing(t,b.node)
        obj[b]=dict(remote=int(b.node>=len(obs.plant.local)),up=u,work=w,down=d,total=u+w+d,
                    speed=(obs.plant.local+obs.plant.edge)[b.node].speed)
    sections={'T':obj}
    if 'R' in mask:
        sections['R']=competition(obs,orders,a,opts)
    if 'M' in mask:
        sections['M']=production(obs,orders,a,opts)
    result={}
    for b in opts:
        row={'T_workload':t.work,**{'T_stage'+str(i):int(b.task==i) for i in (0,1,4,5)}}
        for k,part in sections.items():
            for name,v in part[b].items():
                row[k+'_base_'+name]=part[a][name]
                row[k+'_diff_'+name]=v-part[a][name]
        result[b]=row
    return result
