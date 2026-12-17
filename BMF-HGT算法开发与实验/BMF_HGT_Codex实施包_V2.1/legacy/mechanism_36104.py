from itertools import product
from functools import lru_cache
import csv
# Two orders, dedicated local processors and manufacturing, one edge, one FCFS AGV.
# Integer times; edge duration includes fixed communication, conservatively reserves edge throughout.
def solve(L,E,m,h,q,arrival):
 @lru_cache(None)
 def visit(t,c,g,edge):
  # c: scheduled result times; g: delivery completion times, -1 unscheduled
  g=list(g)
  free=max([0]+g)
  if free<=t:
   eligible=[j for j in range(2) if g[j]<0 and 0<=c[2*j]<=t]
   if eligible:
    j=min(eligible,key=lambda j:(c[2*j],j));g[j]=t+h[j]
  g=tuple(g)
  if all(v>=0 for v in c):
   flow=sum(c[2*j+1]+q[j]-arrival[j] for j in range(2))/2
   response=sum(c[2*j]-arrival[j]+c[2*j+1]-max(c[2*j]+m[j],g[j]) for j in range(2))/4
   return ((flow,response,()),(response,flow,()),(flow,response,()))
  ready=[]
  for j in range(2):
   if c[2*j]<0 and arrival[j]<=t:ready.append(2*j)
   elif c[2*j]>=0 and g[j]>=0 and c[2*j+1]<0 and max(c[2*j]+m[j],g[j])<=t:ready.append(2*j+1)
  actions=[(i,k) for i in ready for k in (0,1) if k==0 or edge<=t]
  future=[v for v in (*arrival,*c,*g,edge,*[c[2*j]+m[j] for j in range(2) if c[2*j]>=0]) if v>t]
  if future:actions.append((-1,0))
  vals=[]
  for i,k in actions:
   cc=list(c);ee=edge;tt=t
   if i<0:tt=min(future)
   else:
    cc[i]=t+(E if k else L)
    if k:ee=cc[i]
   result=visit(tt,tuple(cc),g,ee)
   vals.append(((i,k),tuple((a,b,((t,i,k),)+tr) for a,b,tr in result)))
  # exact flow and exact response (ties favor other metric)
  opt=min(v[1][0] for v in vals); comp=min(v[1][1] for v in vals)
  # myopic local manufacturing benefit: immediate next-stage readiness reduction,
  # tie by shortest execution then index. No deliberate waiting if ready.
  def rank(a):
   i,k=a
   if i<0:return (-1,0,0,0)
   j=i//2;dur=E if k else L
   # C1 triggers manufacturing and logistics; C2 triggers tail immediately.
   # immediate M1/M2 start reduction equals local duration reduction here.
   gain=L-dur
   return (gain,-dur,-i,k)
  greedy=max(vals,key=lambda v:rank(v[0]))[1][2]
  return opt,comp,greedy
 return visit(0,(-1,)*4,(-1,)*2,0)
if __name__=='__main__':
 rows=[];example=None
 for L,E,ma,mb,ha,hb,qa,qb,ab in product((4,),(2,),(1,4),(1,4),(1,5),(1,5),(1,5),(1,5),(0,2)):
  args=(L,E,(ma,mb),(ha,hb),(qa,qb),(0,ab));o,c,g=solve(*args)
  rows.append([L,E,ma,mb,ha,hb,qa,qb,ab,o[0],o[1],c[1],c[0],g[0],g[1]])
  if example is None or c[1]-o[0]>example[0]:example=(c[1]-o[0],args,o,c,g)
 with open('/mnt/data/mechanism_36104.csv','w') as f:
  w=csv.writer(f);w.writerow('L E ma mb ha hb qa qb arrivalB opt_flow opt_response comp_flow comp_response greedy_flow greedy_response'.split());w.writerows(rows)
 print('N',len(rows),'means', [sum(r[i] for r in rows)/len(rows) for i in range(9,15)])
 print('strict objective conflict',sum(r[11]>r[9] for r in rows),'greedy gap',sum(r[13]>r[9] for r in rows));print('example',example)
 # H2: compare optimal first edge assignment sets via simple independent two-station analytic case
 for a,b in [(8,0),(0,12)]:
  print('H2',a,b,[(max(a,2)+4+max(b,6)+10)/2,(max(a,6)+4+max(b,2)+10)/2])
