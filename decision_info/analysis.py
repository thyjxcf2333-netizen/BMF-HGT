"""Paired scenario bootstrap. Keep the two arrival regimes together in every draw."""
from collections import defaultdict,Counter
from itertools import combinations
import numpy as np
from .study import CFG,LOADS,GROUPS,read,write,save,ids,head


def states(name):
    groups=defaultdict(list)
    for r in read(name):
        groups[r['load'],int(r['case']),int(r['step'])].append(r)
    return groups


def decisions():
    stats=defaultdict(Counter)
    chosen=[]
    for (l,i,k),g in states('offline').items():
        a=next(r for r in g if r['node']==r['eft'])
        assert all(float(r['gain'])==float(a['flow'])-float(r['flow']) for r in g)
        for m in GROUPS:
            c=stats[l,i,m]
            best=min(g,key=lambda r:(-float(r[m]),r!=a,int(r['node'])))
            b=best if float(best[m])>CFG['threshold'] else a
            y=float(b['gain'])
            chosen.append(dict(load=l,case=i,step=k,group=m,eft=a['eft'],node=b['node'],estimate=b[m],gain=y))
            c['states']+=1
            c['changed']+=int(b!=a)
            c['harm']+=int(y<0)
            c['benefit']+=int(y>0)
            for r in g:
                if r!=a:
                    c['alts']+=1
                    c['error']+=abs(float(r[m])-float(r['gain']))
            for x,z in combinations(g,2):
                truth=float(x['gain'])-float(z['gain'])
                c['pairs']+=int(truth!=0)
                c['right']+=int(truth*(float(x[m])-float(z[m]))>0)
    write('recommendations',chosen)
    write('offline_counts',[dict(load=l,case=i,method=m,**d) for (l,i,m),d in stats.items()])
    return stats


def dist(stats,split,methods):
    n=len(ids(split))
    rng=np.random.default_rng(CFG['bootstrap'])
    ix=np.vstack([np.arange(n),rng.integers(n,size=(CFG['draws'],n))])
    result={}
    for m in methods:
        for l in LOADS:
            rows=[stats[l,i,m] for i in ids(split)]
            def vals(k):
                return np.array([float(r[k]) for r in rows])[ix]
            def ratio(x,y):
                den=vals(y).sum(1)
                return np.divide(vals(x).sum(1),den,out=np.full(len(den),np.nan),where=den>0)
            if split=='offline':
                d=dict(mae=(vals('error')/vals('alts')).mean(1),rank=ratio('right','pairs'),
                       harmful=ratio('harm','changed'),harm_state=ratio('harm','states'),
                       share=ratio('changed','states'))
            else:
                d={k:vals(k).mean(1) for k in ('flow','ms','changes')}
            result[l,m]=d
        result['macro',m]={k:np.mean([result[l,m][k] for l in LOADS],axis=0) for k in d}
    write(split+'_summary',[dict(load=l,method=m,**{k:v[0] for k,v in d.items()}) for (l,m),d in result.items()])
    return result


def interval(x):
    lo,hi=np.nanquantile(x[1:],[.025,.975])
    return dict(value=x[0],lo=lo,hi=hi,draws=int(np.isfinite(x[1:]).sum()))


def compute():
    off=dist(decisions(),'offline',GROUPS)
    paired={(r['load'],int(r['case']),r['method']):r for r in read('closed')}
    cl=dist(paired,'closed',['EFT',*GROUPS])
    ci=[]
    for l in [*LOADS,'macro']:
        for a,b in [('G4','G2'),('G3','G1'),('G2','G1'),('G4','G3'),('G4','G1')]:
            x,y=off[l,a],off[l,b]
            for metric,d in [('mae_reduction',1-x['mae']/y['mae']),('rank_gain',x['rank']-y['rank']),
                             ('harm_diff',x['harmful']-y['harmful'])]:
                ci.append(dict(load=l,method=a,base=b,metric=metric,**interval(d)))
        for a in GROUPS:
            x=cl[l,a]['flow']
            y=cl[l,'EFT']['flow']
            ci.append(dict(load=l,method=a,base='EFT',metric='flow_reduction',**interval(1-x/y)))
            ci.append(dict(load=l,method=a,base='EFT',metric='flow_diff',**interval(x-y)))
    write('paired',ci)
    d={r['metric']:r for r in ci if r['load']=='macro' and r['method']=='G4' and r['base'] in ('EFT','G2')}
    gate={k:bool(d[k]['value']>=v) for k,v in CFG['gate'].items()}
    gate['harmful']=bool(d['harm_diff']['value']<0 and all(off[l,m]['share'][0]>0
                                                    for l in LOADS for m in ['G4','G2']))
    gate['flow_ci']=bool(d['flow_reduction']['lo']>0)
    save('gate',dict(commit=head(),checks=gate,passed=all(gate.values())))
    print(gate)


if __name__=='__main__':
    compute()
