"""Post-hoc reconstruction from task records, never called by the policy."""
from .common import *
from statistics import median


def parse(r):
    return [tuple(map(int,x.split(',')[1:])) for x in r['traces'].split(';')]


def verify_row(sc,r):
    traces=parse(r)
    available=defaultdict(list)
    assert len(traces)==7*N
    flows=[]
    for o in sc.orders:
        j=o.id
        for i,t in enumerate(o.tasks):
            ready,assigned,res,up,start,end,done=traces[j*7+i]
            assert ready==max([o.arrival]+[traces[j*7+p][-1] for p in t.parents])
            assert ready<=assigned<=up<=start<end<=done
            if t.kind=='C':
                assert res in sc.plant.nodes(o,t)
                if assigned>ready:
                    assert assigned>=o.arrival
            elif t.kind=='M':
                assert res==o.station
            else:
                assert 0<=res<sc.plant.agvs
            u,w,d=sc.plant.timing(t,res)
            assert assigned+u==up and end+d==done and end-start==max(1,(w*sc.scale[j][i]+500)//1000)
            available[t.kind,res].append((start,end))
        flows.append(traces[j*7+6][-1]-o.arrival)
    for times in available.values():
        intervals=sorted(times)
        assert all(p[1]<=q[0] for p,q in zip(intervals,intervals[1:]))
    assert list(map(int,r['flows'].split()))==flows
    assert sum(flows)==(int(r['real_sum']) if 'real_sum' in r else float(r['flow'])*N)


def compare(key,row,pair,role,raw):
    load,case,k=key
    c={x['action']:x for x in raw}
    alt=c[row['outside']]
    ref=c[row['union']]
    x,y=parse(ref),parse(alt)
    j,t,n=map(int,row['outside'].split('.'))
    index=7*j+t
    sc=scene(load,case)
    job=sc.orders[j].tasks[t]
    # Compare selected extra action against the best restricted action.
    f=[x[i][-1]-y[i][-1] for i in range(6,7*N,7)]
    assert sum(f)==int(ref['real_sum'])-int(alt['real_sum'])
    delta=lambda p:sum(q[p]!=r[p] for q,r in zip(x,y))
    def wait(z,i):
        return z[i][4]-z[i][3]
    def changed(kind):
        return sum(x[7*o.id+i][0]!=y[7*o.id+i][0] for o in sc.orders
                   for i,v in enumerate(o.tasks) if v.kind==kind)
    return dict(pair=pair,role=role,load=load,case=case,step=k,time=row['time'],
        n=row['n'],tasks=row['tasks'],union=row['union'],extra_action=row['outside'],
        work=job.work,parents=' '.join(map(str,job.parents)),ready=y[index][0],
        task_wait=int(row['time'])-y[index][0],node_before=x[index][2],node_after=n,
        same_mapping=int(all(p[2]==q[2] for p,q in zip(x,y))),
        selected_end_before=x[index][-1],selected_end_after=y[index][-1],
        queue_changes=sum(wait(x,i)!=wait(y,i) for i in range(7*N) if i%7 in (0,1,4,5)),
        ready_C=changed('C'),ready_M=changed('M'),ready_L=changed('L'),start_changes=delta(4),
        extra_over_union=sum(f)/N,own=f[j]/N,other=(sum(f)-f[j])/N,finish_delta=' '.join(map(str,f)))


def history():
    old=group(read('history.csv'))
    raw=group(read('history_events.csv.gz'))
    data=[]
    for i,p in enumerate(read('matches.csv'),1):
        for role,j,k in [('positive','case','step'),('control','control','at')]:
            key=p['load'],int(p[j]),int(p[k])
            row,=old[key]
            assert (float(row['D'])>0)==(role=='positive')
            data.append(compare(key,row,i,role,raw[key]))
    write('transmission.csv',data)
    for role in ['positive','control']:
        rows=[r for r in data if r['role']==role]
        print(role,len(rows),'unique',len({(r['load'],r['case'],r['step']) for r in rows}),
              {k:sum(r[k]!=0 for r in rows) for k in ['queue_changes','ready_C','ready_M','ready_L','same_mapping']},
              'other helped',sum(r['other']>0 for r in rows),'own helped',sum(r['own']>0 for r in rows))
    pairs=read('matches.csv')
    print('count exact',sum(p['n']==p['size'] for p in pairs),
          'step distance median/max',median(abs(int(p['step'])-int(p['at'])) for p in pairs),
          max(abs(int(p['step'])-int(p['at'])) for p in pairs))


def verify_saved(split):
    if split=='closed':
        data=read('closed.csv.gz')
        acts=read('closed_actions.csv.gz')
        reward=defaultdict(list)
        for r in acts:
            reward[r['load'],r['case'],r['method']].append(int(r['reward']))
        for r in data:
            trace=reward[r['load'],r['case'],r['method']]
            assert len(trace)==K and -sum(trace)==N*float(r['flow'])
    else:
        data=read(split+'_events.csv.gz')
        g=group(data)
        for key,rows in group(read(split+'.csv')).items():
            row,=rows
            assert len(g[key])==int(row['n'])
            for r in g[key]:
                assert len(r['suffix'].split(';'))==K-key[-1]
                if split=='history':
                    assert float(row['D'])>=0
    scenes={}
    for r in data:
        key=r['load'],int(r['case'])
        if key not in scenes:
            scenes[key]=scene(*key)
        verify_row(scenes[key],r)
    print(split,'verified event tables',len(data))


if __name__=='__main__':
    if sys.argv[1]=='before':
        history()
        for s in ('history','dev','freeze'):
            verify_saved(s)
    else:
        for s in ('test','closed'):
            verify_saved(s)
