"""Complete P1 episodes. Time all online work, leave file I/O and external events out."""
from time import perf_counter
from multiprocessing import get_context
from collections import Counter
from .common import *
from .network import network,LEARN,graph,torch
from .aggregate import read,table,group,check,REPORT

def load_model(method):
    kind=method if method in LEARN['methods'] else 'bmf'
    stage={'ppo':445,'ddqn':446}.get(method,444)
    path=BASE/str(stage)/(method if stage!=444 else kind)/'last.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=network(kind).eval()
    net.load_state_dict(ck['model'])
    head=None
    if method=='ddqn':
        head=torch.nn.Linear(net.hidden,1)
        head.load_state_dict(ck['head'])
    return net,head,sha256(path.read_bytes()).hexdigest()

class Decide:
    def __init__(self,method):
        self.method=method
        self.parts=Counter()
        self.net=self.head=None
        self.hash=None
        if method not in ('short','top2'):
            self.net,self.head,self.hash=load_model(method)
    def scores(self,g):
        h=self.net.encode([g])[0]
        if self.head is not None:
            from src.models.bmf_hgt import Layout
            l=Layout(g.types,g.edges,g.rel,g.attributes)
            z=self.net._branch(l,h,g.endpoints,g.features)
            return self.head(z).flatten()
        y=self.net.score(g,h)
        return y.logits if self.method=='ppo' else y.scores
    def __call__(self,obs):
        start=perf_counter()
        opts=pool(obs)
        self.parts['pool_s']+=perf_counter()-start
        if len(opts)==1 or self.method=='short':
            return opts[0]
        if self.net is not None:
            start=perf_counter()
            g=graph(obs,opts)
            self.parts['graph_s']+=perf_counter()-start
            start=perf_counter()
            pred=self.scores(g)
            assert torch.isfinite(pred).all()
            self.parts['inference_s']+=perf_counter()-start
            scores=pred.tolist()
            opts=sorted(opts,key=lambda a:(-scores[g.actions.index(a)],a))
        if self.method in ('top2','bmf2'):
            start=perf_counter()
            choice=choose(obs,opts[:2])
            self.parts['search_s']+=perf_counter()-start
            return choice
        return opts[0]

@torch.inference_mode()
def episode(job):
    key,method,folder,policy=job
    path=folder/('_'.join(map(str,(*key,method)))+'.json')
    if path.exists():
        return json.loads(path.read_text())['row']
    sc=scene(*key)
    env=Active(sc)
    agent=policy(method)
    actions=[]
    while not env.done:
        start=perf_counter()
        obs=env.observe()
        a=agent(obs)
        elapsed=perf_counter()-start
        _,reward,_=env.step(a)
        actions.append([obs.time,*a,reward,elapsed])
    row=summary(sc,key,method,env,sum(x[-1] for x in actions),len(actions))
    save(path,dict(row=row,parts=agent.parts,actions=actions,flow_times=env.flow_times,model=agent.hash))
    return row

def run(stage,name,keys,methods,policy=Decide,workers=16):
    torch.set_num_threads(1)
    out=metadata(stage,name)
    jobs=[(key,method,out/name,policy) for key in keys for method in methods]
    start=perf_counter()
    rows=[]
    with get_context('fork').Pool(workers,maxtasksperchild=1) as procs:
        for r in procs.imap_unordered(episode,jobs):
            rows.append(r)
            if len(rows)%10==0 or len(rows)==len(jobs):
                print(name,len(rows),len(jobs),perf_counter()-start,flush=True)
    check(rows)
    table(out/f'{name}.csv',sorted(rows,key=lambda r:tuple(r.values())[:5]))
    table(REPORT/f'{name}.csv',group(rows,('n','c','mode','method')))

def small():
    return [key for key in cases('first') if key[0]==100 and key[2]=='A']

if __name__=='__main__':
    stage=int(sys.argv[1])
    run(stage,'screen'+str(stage),small(),{444:['gnn','rel','hgt','bmf','bmf2'],445:['ppo'],446:['ddqn']}[stage])
