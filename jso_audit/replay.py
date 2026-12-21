"""Check frozen traces by a second timing calculation; no training or model changes."""
import json
from collections import defaultdict
from statistics import mean
from math import isclose
from dataclasses import asdict
from jso.common import get_cases
from jso.env import MEC
from jso.baselines import play,rule
from jso.ppo import setup,rollout
from jso.evaluate import weights
from .shared import OLD,P,read,save

VARIANTS=('base','early','parallel','no_dependencies','no_download','no_comm',
          'kib','rate_as_MB','entry_upload','serial_input_then_dependency')


def calculate(ins,events,variant):
    """Replay immutable task order and node choices for a single UE and ES."""
    assert ins.users==ins.servers==1 and variant in VARIANTS
    scale={'no_comm':0.,'kib':1024/1000,'rate_as_MB':1/8}.get(variant,1.)
    parents={j for t in ins.tasks for j,_ in t.parents}
    compute=[[0.],[0.]*P['edge_cores']]
    now=free=joules=0.
    finish={}
    node={}
    end=[]
    for e in events:
        i,m=e['task'],e['node']
        t=ins.tasks[i]
        assert i not in finish and not (m and t.local)
        node[i]=m
        if variant!='early':
            now=max([now]+[finish[j] for j,b in t.parents])
        arrival=0.
        if m:
            arrival=now if variant=='parallel' else max(free,now)
            upload=t.bits/P['uplink_bps']*scale
            if variant=='entry_upload' and t.parents:
                upload=0.
            joules+=upload*P['tx_w']
            if variant=='base':
                assert abs(e['upload_start']-arrival)<1e-10
            free=arrival=arrival+upload
        est=0.
        for j,b in t.parents:
            dt=0.
            if node[j]!=m and variant!='no_dependencies':
                dt=scale*b/P['uplink_bps' if m else 'downlink_bps']
                joules+=dt*P['tx_w' if m else 'rx_w']
            origin=finish[j]
            if variant=='serial_input_then_dependency' and dt and m:
                origin=max(origin,arrival)
            est=max(est,origin+dt)
        core=min(range(len(compute[m])),key=compute[m].__getitem__)
        start=max(now,est,arrival,compute[m][core])
        duration=t.cycles/P['edge_core_cycles_per_s' if m else 'local_cycles_per_s']
        finish[i]=compute[m][core]=start+duration
        if not m:
            joules+=P['kappa']*P['local_cycles_per_s']**P['zeta']*duration
        download=0.
        if i not in parents:
            if m and variant!='no_download':
                download=scale*t.result/P['downlink_bps']
            joules+=P['rx_w']*download
            end.append(finish[i]+download)
        if variant=='base':
            assert e['core']==core
            for key,val in [('decision',now),('arrival',arrival),('est',est),('start',start),
                            ('finish',finish[i]),('download',download)]:
                assert abs(e[key]-val)<1e-10,(i,key,val,e[key])
    assert len(finish)==len(ins.tasks)
    return dict(application_ms=max(end)*1000,ft_ms=max(finish.values())*1000,
                mean_ft_ms=mean(finish.values())*1000,energy_j=joules)


def run():
    setup()
    recorded=read(OLD/'records/review/cases.csv')
    rows=[]
    variants=[]
    for n in (10,15):
        for ins in get_cases(n,'test'):
            name=f'{n}_{ins.seed}.json'
            log=json.loads((OLD/'records/evaluation/traces'/name).read_text())
            log['Optimal']=json.loads((OLD/'records/certificates'/name).read_text())
            for method,events in log.items():
                data=calculate(ins,events,'base')
                original,=[r for r in recorded if int(r['seed'])==ins.seed and r['method']==method]
                for old,key in [('latency_ms','application_ms'),('energy_j','energy_j')]:
                    assert isclose(float(original[old]),data[key],abs_tol=1e-9,rel_tol=1e-12)
                if method=='Local':
                    assert abs(sum(t.cycles for t in ins.tasks)/1.2e6-data['application_ms'])<1e-8
                rows.append(dict(n=n,seed=ins.seed,method=method,**data))
        net=weights(n)
        for ins in get_cases(n,'validation'):
            for method in ('Local','Remote','HEFT','JSO-PPO'):
                if method=='JSO-PPO':
                    env=rollout(net,ins,False)[0]
                else:
                    env=MEC(ins)
                    play(env,rule(env,method))
                log=[asdict(e) for e in env.events]
                for v in VARIANTS:
                    r=calculate(ins,log,v)
                    if v=='base':
                        base=r['application_ms']
                    variants.append(dict(n=n,seed=ins.seed,method=method,variant=v,**r,
                                         diff_ms=r['application_ms']-base))
    assert len(rows)==140 and sum(r['n'] for r in rows)==1750
    assert all(abs(r['diff_ms'])<1e-9 for r in variants if r['method']=='Local')
    save('original_check.csv',rows)
    save('validation_cases.csv',variants)
    groups=defaultdict(list)
    for r in variants:
        groups[r['n'],r['method'],r['variant']].append(r)
    save('validation.csv',[dict(n=n,method=m,variant=v,instances=len(group),
         **{k:mean(r[k] for r in group) for k in ['application_ms','ft_ms','mean_ft_ms','diff_ms']})
         for (n,m,v),group in groups.items()])
    print('Original traces',len(rows),'actions',sum(r['n'] for r in rows),'fixed-plan validation',len(variants))


if __name__=='__main__':
    run()
