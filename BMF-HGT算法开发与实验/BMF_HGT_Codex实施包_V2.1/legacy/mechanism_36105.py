from itertools import product
from functools import lru_cache
import csv

def solve(L,E,m,h,q,arrival):
 @lru_cache(None)
 def visit(t,c,g,edge):
  g=list(g)
  if max([0]+g)<=t:
   eligible=[j for j in range(2) if g[j]<0 and 0<=c[2*j]<=t]
   if eligible:
    j=min(eligible,key=lambda j:(c[2*j],j));g[j]=t+h[j]
  g=tuple(g)
  if all(v>=0 for v in c):
   flow=sum(c[2*j+1]+q[j]-arrival[j] for j in range(2))/2
   resp=sum(c[2*j]-arrival[j]+c[2*j+1]-max(c[2*j]+m[j],g[j]) for j in range(2))/4
   return ((flow,resp,()),)*5
  ready=[]
  for j in range(2):
   if c[2*j]<0 and arrival[j]<=t:ready.append(2*j)
   elif c[2*j]>=0 and g[j]>=0 and c[2*j+1]<0 and max(c[2*j]+m[j],g[j])<=t:ready.append(2*j+1)
  actions=[(i,k) for i in ready for k in (0,1) if k==0 or edge<=t]
  future=[v for v in (*arrival,*c,*g,edge,*[c[2*j]+m[j] for j in range(2) if c[2*j]>=0]) if v>t]
  if future:actions.append((-1,0))
  vals={}
  for i,k in actions:
   cc=list(c);ee=edge;tt=t
   if i<0:tt=min(future)
   else:
    cc[i]=t+(E[i] if k else L[i]);ee=cc[i] if k else edge
   vals[i,k]=tuple((a,b,((t,i,k),)+tr) for a,b,tr in visit(tt,tuple(cc),g,ee))
  def rank(a,feedback=False):
   i,k=a
   if i<0:return (-1e6,0,0)
   j=i//2;d=E[i] if k else L[i]
   tail=q[j] if i%2 else max(m[j],h[j])+min(L[i+1],E[i+1])+q[j]
   if feedback and i%2==0:
    # estimate AGV waiting at candidate completion, and delay imposed on other pending delivery
    wait=max(0,max(g)-t-d)
    other=1-j
    external=h[j] if g[other]<0 and c[2*other]>=0 and c[2*other]<=t+d else 0
    tail+=max(m[j],h[j]+wait)-max(m[j],h[j])-external
   return (tail-d,-d,-i)
  opt=min(v[0] for v in vals.values());comp=min((v[1] for v in vals.values()),key=lambda z:(z[1],z[0],z[2]))
  greedy=vals[max(actions,key=rank)][2]
  # Both policies shortlist at most two non-wait actions and optionally wait; same generic greedy rollout evaluator.
  def choose(fb,idx):
   shortlist=sorted([a for a in actions if a[0]>=0],key=lambda a:rank(a,fb),reverse=True)[:2]
   if (-1,0) in vals:shortlist.append((-1,0))
   a=min(shortlist,key=lambda a:vals[a][2]);return vals[a][idx]
  return opt,comp,greedy,choose(False,3),choose(True,4)
 return visit(0,(-1,)*4,(-1,)*2,0)

if __name__=='__main__':
 rows=[];example=None
 for la,lb,ma,mb,ha,hb,ab in product((3,7),(3,7),(1,4),(1,4),(1,5),(1,5),(0,2)):
  L=(la,la,lb,lb);E=(2,2,2,2);args=(L,E,(ma,mb),(ha,hb),(2,2),(0,ab))
  o,c,g,b,f=solve(*args)
  rows.append([la,lb,ma,mb,ha,hb,ab,o[0],o[1],c[0],c[1],g[0],b[0],f[0]])
  if example is None or c[0]-o[0]>example[0]:example=(c[0]-o[0],args,o,c)
 with open('/mnt/data/mechanism_36105.csv','w') as out:
  w=csv.writer(out);w.writerow('la lb ma mb ha hb arrivalB opt_flow opt_response comp_flow comp_response greedy_flow generic_flow feedback_flow'.split());w.writerows(rows)
 print('N',len(rows),'means',[sum(r[i] for r in rows)/len(rows) for i in range(7,14)])
 print('conflicts',sum(r[9]>r[7] for r in rows),'feedback WTL',[sum(fn(r[13],r[12]) for r in rows) for fn in (lambda a,b:a<b,lambda a,b:a==b,lambda a,b:a>b)])
 print('example',example)
