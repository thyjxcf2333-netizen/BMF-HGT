"""Arithmetic on archived records only. Never open the simulator."""
from statistics import mean
from .common import *
from .run import code


def main():
    verify()
    assert code()==meta('sealed')['source']
    stats={(r['load'],r['metric']):float(r['value']) for r in read('intervals.csv')}
    episodes=read('closed.csv.gz')
    assert len(episodes)==640
    traces=read('closed_actions.csv.gz')
    assert len(traces)==640*K
    bycase=defaultdict(list)
    for r in traces:
        bycase[r['load'],r['case'],r['method']].append(r)
    for r in episodes:
        series=bycase[r['load'],r['case'],r['method']]
        assert [int(s['step']) for s in series]==list(range(K))
        assert sum(int(s['sim_steps']) for s in series)==int(r['sim_steps'])
        assert -sum(int(s['reward']) for s in series)==sum(map(int,r['flows'].split()))==float(r['flow'])*N
        for x in series:
            assert int(x['allowed'])<=int(x['legal'])
            assert int(x['sims'])==(0 if x['method']=='R' or x['legal']=='1' else int(x['legal']))
    for m in 'RTNJU':
        x=mean(float(r['flow']) for r in episodes if r['method']==m)
        assert x==stats['macro','closed_'+m]
    rows=read('test.csv')
    records=group(read('test_events.csv.gz'))
    assert len(rows)==len(records)==1024
    contrast=[]
    for r in rows:
        data=records[r['load'],int(r['case']),int(r['step'])]
        options={x['action']:x for x in data}
        a,=[x for x in options if options[x]['original']=='1']
        assert a==r['base']
        sets={'R':[a],'J':list(options)}
        for m in 'NT':
            sets[m]=[x for x in options if options[x][m]=='1']
        sets['U']=set(sets['T']+sets['N'])
        y={m:min(int(options[b]['real_sum']) for b in g) for m,g in sets.items()}
        for m,k in zip('NTJ','ABC'):
            assert float(r[k])*N==y['R']-y[m]
        assert float(r['D'])*N==y['U']-y['J']
        for m,g in sets.items():
            b=r['pick_'+m]
            assert b in g
            assert float(r['gain_'+m])*N==y['R']-int(options[b]['real_sum'])
            if len(options)>1:
                assert int(options[b]['predicted_sum'])==min(int(options[x]['predicted_sum']) for x in g)
        if float(r['predicted_D'])>0:
            diff=float(r['gain_J'])-float(r['gain_U'])
            contrast.append(dict(load=r['load'],case=r['case'],step=r['step'],target=float(r['D']),
                  estimate=float(r['predicted_D']),J=r['pick_J'],U=r['pick_U'],net=diff))
        else:
            assert r['pick_J']==r['pick_U']
    for l in [*LOADS,'all']:
        for label in ['positive','negative','all']:
            d=[r['net'] for r in contrast if (r['load']==l or l=='all')
               and (label=='all' or (r['target']>0)==(label=='positive'))]
            print(l,label,'alerts',len(d),'better/tied/worse',sum(x>0 for x in d),d.count(0),
                  sum(x<0 for x in d),'sum of paired differences',sum(d))
    assert sum(r['net'] for r in contrast)/len(rows)==stats['macro','J_minus_U']
    print('verified',len(rows),'states',len(episodes),'episodes',len(traces),'decisions')
    if not (OUT/'alerts.csv').exists():
        write('alerts.csv',contrast)
    else:
        assert read('alerts.csv')==[{k:str(x) for k,x in r.items()} for r in contrast]


if __name__=='__main__':
    main()
