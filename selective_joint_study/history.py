"""M0 arithmetic only. Reuse all prior forecasts and outcomes."""
from .common import *


def history():
    states=load(OLD/'test.csv')
    reports={key(x):x for x in load(OLD/'alerts.csv')}
    events=grouped(load(OLD/'test_events.csv.gz'))
    assert len(states)==1024 and len(reports)==54 and len(events)==1024
    totals=defaultdict(list)
    raw=[]
    for r in states:
        cases=events[key(r)]
        assert len(cases)==int(r['n'])
        y={x['action']:int(x['real_sum']) for x in cases}
        u={x['action'] for x in cases if int(x['T']) or int(x['N'])}
        true=(min(y[a] for a in u)-min(y.values()))/N
        assert true==float(r['D'])
        if len(y)>1:
            v={x['action']:int(x['predicted_sum']) for x in cases}
            assert min(v[a] for a in u)-min(v.values())==N*float(r['predicted_D'])
        j,b=r['pick_J'],r['pick_U']
        delta=(y[b]-y[j])/N
        assert delta==float(r['gain_J'])-float(r['gain_U'])
        if key(r) not in reports:
            assert float(r['predicted_D'])==0 and j==b
            continue
        a=reports[key(r)]
        assert float(r['predicted_D'])>0 and delta==float(a['net']) and true==float(a['target'])
        arr=[int(x) for x in cases[0]['arrivals'].split() if int(x)<=int(r['time'])]
        assert len(arr)==int(r['arrived'])
        dense=sum(t<min(arr)+C['window'] for t in arr)>=C['dense']
        gap=int(r['time'])-max(arr)
        group=(r['load'],int(len(arr)==N))
        totals[group].append((true>0,delta))
        raw.append(dict(load=r['load'],case=r['case'],step=r['step'],complete=group[1],
                  dense=int(dense),gap=gap,trigger=int(dense and gap>=C['quiet']),opportunity=true,net=delta))
    summary=[]
    for (l,done),goal in zip([(l,d) for l in L for d in (0,1)],[(17,7,-1.0625),(5,2,.25),(7,2,-2.8125),(25,19,3.5)]):
        z=totals[l,done]
        y,net=zip(*z)
        assert (len(z),sum(y),sum(net))==goal
        summary.append(dict(load=l,complete=done,alerts=len(z),hits=sum(y),net=sum(net),
                        better=sum(t>0 for t in net),tie=net.count(0),worse=sum(t<0 for t in net)))
    write('old_groups.csv',summary)
    write('old_alerts.csv',raw)
    episodes=load(OLD/'episodes.csv')
    assert len(episodes)==640
    avg={m:sum(float(x['flow']) for x in episodes if x['method']==m)/128 for m in 'RTNJU'}
    assert avg['R']==39.4931640625 and avg['J']==38.8701171875
    print('old flows',avg,'proxy alerts',sum(r['trigger'] for r in raw))


def inputs():
    old=set()
    seen=set()
    for f in ('joint_study/records/inputs','decision_info/records/inputs','arrival_cf/records/inputs',
              'jso_p1_v0/records/scenarios','jso_p1_v1/records/inputs','jso_p1_v2/records/inputs',
              'jso_node/records/inputs','eft_study/records/inputs'):
        for row in load(ROOT.parent/(f+'.csv')):
            old.add(row['signature'])
            for k in ('case','seed','scenario','id'):
                if row.get(k,'').isdigit():
                    seen.add(int(row[k]))
    assert C['loads']=={l:json.loads((ROOT.parent/'eft_study/config.json').read_text())['loads'][l] for l in L}
    data=[]
    for split,ids in [('pilot',C['pilot']),('test',range(C['start'],C['start']+C['count']))]:
        for i in ids:
            assert i not in seen
            seen.add(i)
            anchor=scene(L[0],i)
            for l in L:
                sc=scene(l,i)
                h=signature(sc)
                assert h not in old and sc.scale==anchor.scale and sc.plant==anchor.plant
                assert len(sc.orders)==N and len(sc.plant.edge)==C['edges']
                assert [(o.id,o.station,o.tasks) for o in sc.orders]==[(o.id,o.station,o.tasks) for o in anchor.orders]
                old.add(h)
                data.append(dict(split=split,load=l,case=i,signature=h,work=f'v44/{i}/work',
                         duration=f'v44/{i}/duration',arrival=f'concurrency/{i}/arrival'))
    write('inputs.csv',data)
    print('distinct scenes',len(data))


if __name__=='__main__':
    history()
    inputs()
