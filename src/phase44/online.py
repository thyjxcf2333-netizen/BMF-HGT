"""Online P2 inference with a single layout and batched relation transformations."""
from time import perf_counter
from src.models.bmf_hgt import Layout
from .common import *
from .network import graph,torch
from .evaluate import Decide,run
from .search import Tree,CONFIG

LARGE=json.loads((ROOT/'configs/phase44/large.json').read_text())

class Relations:
    def __init__(self,rel):
        self.rel=rel
    def project(self,x,weights):
        b,e,h,d=x.shape
        maps=weights.index_select(0,self.rel).view(e*h,d,d)
        messages=x.permute(1,2,0,3).reshape(e*h,b,d)
        return torch.bmm(messages,maps).view(e,h,b,d).permute(2,0,1,3)

def scores(net,g,method,head=None):
    # Graph builder receives only the legal pool. Layout is shared across every
    # encoder and feedback layer and all actions. Training code remains unchanged.
    assert g.mask.all() and len(g.actions)<=net.chunk_size
    l=Layout(g.types,g.edges,g.rel,g.attributes)
    l.relations=Relations(g.rel)
    h=l.nodes.project(g.x[None],net.input)+net.type_bias(g.types)
    for layer in net.encoder:
        h=layer(l,h,net.edge_features)
    z=net._branch(l,h[0],g.endpoints,g.features)
    output=head if head is not None else net.policy if method=='ppo' else net.benefit
    return output(z).flatten()

def tie_scores(values):
    # Equal idle replicas may differ at float32 roundoff. Group near ties
    # against the highest remaining score; Decide then compares action IDs.
    a=values.tolist()
    high=-float('inf')
    for i in sorted(range(len(a)),key=lambda i:-a[i]):
        if high-a[i]>1e-6 or high==-float('inf'):
            high=a[i]
        a[i]=high
    return values.new_tensor(a)

class Fast(Decide):
    def scores(self,g):
        return tie_scores(scores(self.net,g,self.method,self.head))

class FastTree(Tree):
    def probs(self,x,opts):
        if not self.prior or len(opts)==1:
            return [1/len(opts)]*len(opts)
        self.parts['prior_calls']+=1
        return (tie_scores(scores(self.net,graph(x,opts),'bmf'))/CONFIG['temperature']).softmax(0).tolist()

def policy(method):
    return FastTree(method) if method in CONFIG['variants'] else Fast(method)

@torch.inference_mode()
def verify():
    torch.set_num_threads(1)
    out=metadata(448,'fast_check')
    results=[]
    for n in LARGE['timing_scales']:
        for mode in ('A','B'):
            env=Active(scene(n,'C4',mode,448001))
            probes=[]
            for _ in range(80):
                x=env.observe()
                opts=pool(x)
                if len(opts)>1 and len(probes)<16:
                    probes.append(graph(x,opts))
                env.step(opts[0])
            for method in ('gnn','rel','hgt','bmf','ppo','ddqn'):
                agent=Fast(method)
                error=0
                assert len(probes)==16
                a=b=0.
                for g in probes:
                    t=perf_counter()
                    old=tie_scores(Decide.scores(agent,g))
                    a+=perf_counter()-t
                    t=perf_counter()
                    new=agent.scores(g)
                    b+=perf_counter()-t
                    torch.testing.assert_close(new,old,rtol=1e-4,atol=1e-5)
                    rank=lambda v:sorted(range(len(g.actions)),key=lambda j:(-float(v[j]),g.actions[j]))
                    assert rank(old)[:2]==rank(new)[:2]
                    error=max(error,float((old-new).abs().max()))
                results.append(dict(n=n,mode=mode,method=method,probes=len(probes),
                                    error=error,original_s=a,vectorized_s=b))
    table(out/'equivalence.csv',results)
    for m in ['hgt','bmf','ppo','ddqn']:
        subset=[r for r in results if r['method']==m]
        print(m,max(r['error'] for r in subset),sum(r['original_s'] for r in subset),
              sum(r['vectorized_s'] for r in subset))

if __name__=='__main__':
    name=sys.argv[1]
    if name=='verify':
        verify()
    elif name=='main':
        run(448,'large',sorted(cases('first')+cases('focus'),key=lambda k:-k[0]),
            LARGE['matrix'],policy,LARGE['workers'])
    elif name=='stress':
        run(448,'stress',cases('stress'),LARGE['stress'],policy,LARGE['workers'])
    elif name=='mechanism':
        keys=[k for k in cases('first')+cases('focus') if k[0]==1000 and k[1] in ('C3','C4') and k[2]=='A']
        run(448,'mechanism',keys,LARGE['mechanism'],policy,LARGE['workers'])
