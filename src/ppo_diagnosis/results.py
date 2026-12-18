"""All estimates use paired episodes or explicitly named common states."""
import csv
from math import sqrt
from collections import defaultdict
import numpy as np
from .common import *


def records(path):
    with (DATA/path).open() as f:
        return list(csv.DictReader(f))


def avg(rows,key):
    return mean(float(r[key]) for r in rows)


def rms(x):
    return sqrt(mean(z*z for z in x))


def corr(x,y):
    return float(np.corrcoef(x,y)[0,1])


def compare(a,b):
    d=[x-y for x,y in zip(a,b,strict=True)]
    return dict(delta=mean(d),wins=sum(x<0 for x in d),ties=d.count(0),losses=sum(x>0 for x in d))


def value(diag,key='v'):
    errors=[(r[key]-r['mc'])*UNIT for r in diag]
    return dict(rmse=rms(errors),mae=mean(map(abs,errors)),bias=mean(errors),
                correlation=corr([r[key] for r in diag],[r['mc'] for r in diag]))


def validation():
    groups=defaultdict(list)
    probes=defaultdict(list)
    bycase=[]
    for s in VALID:
        v=read(DATA/'validation'/f'{s}.json')
        assert signature(scene(s))==v['signature']
        for log in v['logs']:
            groups[log['mode'],log['k'],int(log['sampled'])].append(log)
        for m,r in v['baselines'].items():
            groups[m,8,0].append(r)
        for r in v['probes']:
            probes[r['mode'],r['k']].append(r)
    def flows(key):
        return [l['mean_flow'] for l in groups[key]]
    perf=[]
    for key,group in groups.items():
        m,k,sample=key
        assert [r['case'] for r in group]==VALID
        fl=flows(key)
        meta=dict(mode=m,k=k,sampled=sample)
        bycase.extend(dict(**meta,case=c,flow=x) for c,x in zip(VALID,fl))
        row=dict(**meta,flow=mean(fl),**compare(fl,flows(('joint',0,sample))))
        multi=[r for g in group for r in g.get('diagnostics',[]) if r['legal']>1]
        if multi:
            row.update(**value([r for g in group for r in g['diagnostics']]),
                       remote=avg(multi,'remote'),nominal=avg(multi,'nominal'))
        else:
            row.update({f:'' for f in ['rmse','mae','bias','correlation','remote','nominal']})
        perf.append(row)
    table(DATA/'performance.csv',perf)
    table(DATA/'by_case.csv',bycase)
    table(DATA/'matched.csv',[dict(reference=m,flow=mean(flows(key)),
             **compare(flows(('joint',8,0)),flows(key))) for key in groups
             for m,k,s in [key] if k==8 and not s])
    table(DATA/'common_states.csv',[dict(mode=m,k=k,n=len(rows),
            **{key:avg(rows,key) for key in ('entropy','relative_entropy','gap','top_p','edge_p',
            'remote','kl0','kl_prev','flip0','flip_prev','task_flip','node_flip','nominal')})
            for (m,k),rows in sorted(probes.items())])
    critics=[]
    for sample in (0,1):
        for g in groups['joint',8,sample]:
            d=g['diagnostics']
            for key in ('v','masked_v','cut_v'):
                critics.append(dict(sampled=sample,case=g['case'],head=key,**value(d,key),
                                    masked_flips=sum(r['masked_flip'] for r in d),
                                    masked_kl=avg([r for r in d if r['legal']>1],'masked_kl')))
    table(DATA/'manufacturing_by_case.csv',critics)
    table(DATA/'manufacturing.csv',[dict(sampled=sample,model=key,**value(
        [r for g in groups['joint',8,sample] for r in g['diagnostics']],key))
        for sample in (0,1) for key in ('v','masked_v','cut_v')])


def advantages():
    raw=records('train/joint_steps.csv')
    table(DATA/'advantages.csv',[dict(update=k,n=len(d),choices=sum(int(r['legal'])>1 for r in d),
        raw_mean=avg(d,'adv'),raw_sd=np.std([float(r['adv']) for r in d]),
        gae_mc_corr=corr([float(r['adv']) for r in d],[float(r['mc'])-float(r['v']) for r in d]),
        gae_mc_rmse=UNIT*rms([float(r['target'])-float(r['mc']) for r in d]),
        pre_rmse=UNIT*rms([float(r['v'])-float(r['mc']) for r in d]),
        post_rmse=UNIT*rms([float(r['new_v'])-float(r['mc']) for r in d]),
        z_logp_corr=corr([float(r['z']) for r in multi],
                         [np.log(float(r['new_p'])/float(r['old_p'])) for r in multi]))
        for k in range(1,9) for d in [[r for r in raw if int(r['update'])==k]]
        for multi in [[r for r in d if int(r['legal'])>1]]])
    estimates=[]
    for s in CFG['train_ids']:
        for rec in read(DATA/'forks'/f'train_{s}.json'):
            row=next(r for r in raw if int(r['case'])==s and int(r['step'])==rec['step'])
            j=rec['chosen']
            p,q=np.array(rec['p']),np.array(rec['q'])
            assert abs(p[j]-float(row['old_p']))<1e-5 and abs(q[j]-float(row['new_p']))<1e-5
            costs=np.array([[v['flow'] for v in outcomes] for outcomes in rec['outcomes']])
            diffs=costs@p-costs[:,j]
            estimates.append(dict(case=s,update=rec['update'],step=rec['step'],choices=len(p),
                                adv=float(row['adv'])*UNIT,z=float(row['z']),
                                mc=(float(row['mc'])-float(row['v']))*UNIT,
                                gain=diffs.mean(),draw0=diffs[0],draw1=diffs[1],
                                dp=q[j]-p[j],policy_gain=(p-q)@costs.mean(axis=0)))
    table(DATA/'action_credit.csv',estimates)


def decompose():
    first=[]
    for s in VALID:
        v=read(DATA/'forks'/f'val_{s}.json')
        c=v['changes'][0]
        a,b,d,e=v['initial'],c['after']['flow'],c['old_then_final']['flow'],v['final']
        first.append(dict(case=s,step=c['step'],time=c['time'],old=c['old'],new=c['new'],
                          init=a,new_then_init=b,old_then_final=d,final=e,
                          first_init=b-a,first_final=e-d,later=e-b,total=e-a))
    table(DATA/'divergence.csv',first)
    sides=defaultdict(list)
    for row in records('switches.csv'):
        sides[row['order'],row['route'],int(row['same'])].append(row)
    table(DATA/'attribution.csv',[dict(order=direction,route=route,same=same,n=len(rows),
        contribution=sum(float(r['delta']) for r in rows)/len(VALID),
        **{key:avg(rows,key) if same else '' for key in ('nominal','pending','queue','completion','own_flow','others')})
        for (direction,route,same),rows in sorted(sides.items())])


if __name__=='__main__':
    validation()
    advantages()
    decompose()
