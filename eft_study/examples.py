"""Post-hoc illustrations near the median within each specified diagnosis."""
from statistics import median
from .base import read,OUT,table


def examples():
    candidates=[]
    for x,p in zip(read('classified'),read('planner_states'),strict=True):
        assert all(x[k]==p[k] for k in ['load','case','step','loss','hit'])
        candidates.append({**x,**p})
    out=[]
    for label,fn in [
        ('competition_helped',lambda r:r['load']=='burst' and int(r['rivals'])>0 and int(r['hit'])
           and int(r['own'])<0 and float(r['gain'])==float(r['loss'])>0),
        ('unseen_arrival',lambda r:r['load']=='reference' and int(r['hit']) and float(r['gain'])<0
           and not int(r['fail']) and r['pred']==r['real_visible'] and int(r['arrival_miss'])),
        ('duration_mismatch',lambda r:int(r['nominal_miss'])
           and int(r['fail']) and int(r['arrived'])==16 and not int(r['changed'])),
        ('missed_by_gate',lambda r:r['load']=='low' and not int(r['hit']) and float(r['gain'])>0)]:
        rows=[r for r in candidates if fn(r)]
        if not rows:
            print(label,0)
            continue
        def size(r):
            return max(float(r['loss']),abs(float(r['gain'])))
        center=median(map(size,rows))
        best=min(rows,key=lambda r:abs(size(r)-center))
        out.append(dict(reason=label,pool_size=len(rows),**best))
    table(OUT/'examples.csv',out)


if __name__=='__main__':
    examples()
