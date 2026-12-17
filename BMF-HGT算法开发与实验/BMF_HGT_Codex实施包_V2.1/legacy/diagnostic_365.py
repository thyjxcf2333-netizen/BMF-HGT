from pathlib import Path
from itertools import product
import csv
# Reuse event model and exact reference from 364; instrument equal-budget candidate selection.
src=Path(__file__).with_name('diagnostic_364.py').read_text().split('# B4:')[0]
src=src.replace('mode):','mode, shared=True):',1).replace('and gf<=t]','and (gf<=t or not shared)]').replace("gg[i]=ff=t+h[i]","gg[i]=t+h[i];ff=gg[i] if shared else gf")
src=src.replace("if policy=='B4' and actions:","if policy in ('B4','G2','X2') and actions:")
src=src.replace("   candidates=[(step(a,'B3')[0],a) for a in actions]",'''   if policy in ('G2','X2'):
    def score(a):
     k,i,x=a
     if k=='g': return q[i]+min(L,E)-h[i] if policy=='X2' else q[i]+min(L,E)
     j=i//2; duration=E if x else L
     tail=q[j]+(max(m[j],h[j])+min(L,E) if i%2==0 else 0)
     if policy=='X2' and i%2==0:
      # Predict waiting at the shared AGV and favor short occupation when both jobs need delivery.
      tail=max(m[j],h[j]+(max(0,gf-t-duration) if shared else 0))+min(L,E)+q[j]
      if shared and g[1-j]<0: tail-=h[j]
     return tail-duration
    actions=sorted(actions,key=lambda a:(-score(a),a))[:2]
   candidates=[(step(a,'B3')[0],a) for a in actions]''')
# Waiting evaluated by both budgeted policies identically (up to 2 dispatch + 1 wait).
exec(src)
rows=[]
for shared in (True,False):
 for L,E,ma,mb,qa,qb,ha,hb in product((3,5),(1,2),(1,3),(1,3),(1,4),(1,4),(1,4),(1,4)):
  args=(L,E,(ma,mb),(qa,qb),(ha,hb)); vals=[solve(*args,k,shared)[0] for k in ('B3','G2','X2','B4','opt')];rows.append((int(shared),L,E,ma,mb,qa,qb,ha,hb,*vals))
with open(Path(__file__).with_suffix('.csv'),'w') as f:
 w=csv.writer(f);w.writerow('shared L E ma mb qa qb ha hb B3 G2 X2 B4 OPT'.split());w.writerows(rows)
for shared in (1,0):
 r=[x for x in rows if x[0]==shared];print(shared,len(r),[(sum(x[k]==x[-1] for x in r),round(100*sum((x[k]-x[-1])/x[-1] for x in r)/len(r),3)) for k in range(9,13)]);print('X vs G',*[sum((x[11]-x[10])*i>0 for x in r) for i in (-1,1)],sum(x[11]==x[10] for x in r));print('means',*[sum(x[k] for x in r)/len(r) for k in range(9,14)])
