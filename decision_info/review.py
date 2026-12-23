"""Retrospective opportunity audit, independent of the locked policy."""
from collections import Counter,defaultdict
from statistics import mean
from .study import read,write,LOADS,GROUPS,N,CFG,ids
from .analysis import states


def audit():
    rows=[]
    joint=states('joint')
    assert len(joint)==len(ids('offline'))*len(LOADS)*4*N//CFG['audit_stride']
    for (l,i,k),g in joint.items():
        base,=[float(r['flow']) for r in g if int(r['original'])]
        vals=[min(float(r['flow']) for r in g if int(r[key])) for key in ('fixed','task_eft')]
        n,t=vals
        best=min(float(r['flow']) for r in g)
        assert best<=min(n,t) and max(n,t)<=base
        multi=len({(r['order'],r['task']) for r in g})>1
        rows.append(dict(load=l,case=i,step=k,choices=len(g),multi=int(multi),base=base,
              node=base-n,task=base-t,joint=base-best,extra=n-best,complement=min(n,t)-best))
    write('opportunities',rows)
    result=[]
    for l in [*LOADS,'all']:
        for scope in ['all','multi_task']:
            subset=[r for r in rows if (l=='all' or r['load']==l) and (scope=='all' or r['multi'])]
            d=dict(load=l,scope=scope,states=len(subset))
            for k in ('node','task','joint','extra','complement'):
                d[k+'_positive']=sum(r[k]>0 for r in subset)
                d[k+'_mean']=mean(r[k] for r in subset)
            result.append(d)
    write('space',result)
    tally=[]
    for l in [*LOADS,'all']:
        for m in GROUPS:
            records=[r for r in read('recommendations') if r['group']==m and (l=='all' or r['load']==l)]
            change=[float(r['gain']) for r in records if r['node']!=r['eft']]
            tally.append(dict(load=l,method=m,states=len(records),changes=len(change),
                helpful=sum(x>0 for x in change),harmful=sum(x<0 for x in change),neutral=change.count(0),
                mean_chosen=mean(change),net_per_state=sum(change)/len(records)))
    write('changes',tally)
    examples=[]
    for l in LOADS:
        for sign in [-1,1]:
            pool=[r for r in read('recommendations') if r['group']=='G4' and r['load']==l
                  and float(r['gain'])*sign>0]
            median=sorted(pool,key=lambda r:float(r['gain']))[len(pool)//2]
            examples.append(median)
    write('cases',examples)


if __name__=='__main__':
    audit()
