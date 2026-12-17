"""Independent decision-state check; same 8 candidates and reference model."""
from route_screen_436 import *
from probe4353 import state
@torch.inference_mode()
def main():
 nets=[]
 for i in range(2):
  net=make('action');net.load_state_dict(torch.load(f'{ROOT}/probe4347_action_value_{i}.pt',weights_only=True));nets.append(net.eval())
 th=np.load(ROOT+'/probe4348_threshold.npy');rows=[]
 # warm up compiled code before measurement
 for n,w in [(30,8),(60,16),(120,32)]:
  cp=state(n,w,1,43670000+n,0);e=E(len(cp[0]),w,1);e.arr,e.d,e.station,e.local,e.edge,e.agv=cp[:6];s=(cp[6],tuple(cp[7].flatten()),tuple(cp[8]),tuple(cp[9]),tuple(cp[10]));aa=e.actions(s);ks=choose(e,s);fast_cost(e,s,aa,ks)
  for net in nets:net([subset(e.obs(s),ks)])
 for n,w in [(30,8),(60,16),(120,32)]:
  for j in range(200):
   cp=state(n,w,(j//3)%3,43680000+n*1000+j,j%3);e=E(len(cp[0]),w,1);e.arr,e.d,e.station,e.local,e.edge,e.agv=cp[:6];s=(cp[6],tuple(cp[7].flatten()),tuple(cp[8]),tuple(cp[9]),tuple(cp[10]));aa=e.actions(s);ks=choose(e,s);ref=fast_cost(e,s,aa,ks);truth=dict(zip(ks,ref));best=min(ref)
   cfg=[('A',-1),('A8',-1)]+[(m,i) for m in ['B','C'] for i in range(2)];random.Random(n+j).shuffle(cfg)
   for m,i in cfg:
    t=time.perf_counter_ns();a=e.actions(s);klist=choose(e,s);k=klist[0];cnt=0
    if len(klist)>1:
     if m in ('A','A8'):
      sel=klist[:3] if m=='A' else klist;k=sel[int(fast_cost(e,s,a,sel).argmin())];cnt=len(sel)
     else:
      q=nets[i]([subset(e.obs(s),klist)])[0][0];ix=q.argsort(descending=True).tolist();k=klist[ix[0]];gap=float(q[ix[0]]-q[ix[1]])
      if m=='C' and gap<=th[i]:
       sel=[klist[z] for z in ix[:3]];k=sel[int(fast_cost(e,s,a,sel).argmin())];cnt=len(sel)
    dt=(time.perf_counter_ns()-t)/1000;rows.append([n,j,(j//3)%3,j%3,m,i,len(ks),truth[k],best,truth[k]-best,dt,cnt])
  pd.DataFrame(rows,columns=['orders','case','load','phase','route','seed','candidates','flow','best8','regret','us','rollouts']).to_csv(ROOT+'/route_screen_436_states.csv',index=False);print('states completed',n,len(rows),flush=True)
if __name__=='__main__':main()
