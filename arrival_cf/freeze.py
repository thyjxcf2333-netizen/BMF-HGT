"""The freeze split can select only one common recommendation margin."""
from collections import defaultdict
from statistics import mean
from .common import CFG,IDS,LOADS,meta,read,save,head,table,OUT,sha,check


def states(split):
    data=defaultdict(list)
    for r in read(split+'_candidates'):
        assert int(r['case']) in IDS[split]
        data[r['load'],int(r['case']),int(r['step'])].append(r)
    return data


def choose(rows,method,margin):
    a=next(x for x in rows if x['eft']==x['node'])
    best=min(rows,key=lambda r:(-float(r[method+'_gain']),r!=a,int(r['node'])))
    return best if float(best[method+'_gain'])>margin else a


def calibrate():
    check()
    data=states('freeze')
    stats=[]
    for margin in CFG['margins']:
        regrets=defaultdict(list)
        for (load,case,k),g in data.items():
            for m in ('B','C'):
                best=choose(g,m,margin)
                regret=max(float(r['actual_gain']) for r in g)-float(best['actual_gain'])
                regrets[m,load,case].append(regret)
        scores={m:mean(mean(regrets[m,l,c]) for l in LOADS for c in IDS['freeze']) for m in ('B','C')}
        stats.append(dict(margin=margin,**scores,objective=mean(scores.values())))
    table(OUT/'freeze_grid.csv',stats)
    best=min(stats,key=lambda r:(r['objective'],r['margin']))
    save('frozen',dict(commit=head(),margin=best['margin'],code=meta('freeze_run')['code'],
                       source=sha(OUT/'freeze_candidates.csv'),protocol=meta('freeze_run')['code']['protocol.md']))
    print(best)


if __name__=='__main__':
    calibrate()
