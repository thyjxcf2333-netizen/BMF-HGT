"""Deterministic visible-state PUCT. Cache values only within the same decision tree."""
from math import sqrt
from .common import *
from .network import torch,graph
from .evaluate import load_model,run,small,Counter
from .supervised import leaf_input
from .aggregate import read,group,check

CONFIG=json.loads((ROOT/'configs/phase44/search.json').read_text())

class Node:
    def __init__(self):
        self.n=self.total=0
        self.children={}
        self.value=None

    def select(self,obs,agent):
        if not self.children:
            opts=pool(obs)[:CONFIG['width']]
            prior=agent.probs(obs,opts)
            self.children={a:(p,Node()) for a,p in zip(opts,prior)}
        def key(a):
            p,ch=self.children[a]
            if not ch.n:
                return (0,-p,a)
            return (1,ch.total/ch.n-CONFIG['exploration']*p*sqrt(self.n)/(1+ch.n),a)
        a=min(self.children,key=key)
        return a,self.children[a][1]

class Tree:
    def __init__(self,method):
        self.depth,self.prior,self.leaf=CONFIG['variants'][method]
        self.parts=Counter()
        self.hash=None
        if self.prior or self.leaf:
            self.net,_,self.hash=load_model('bmf')
        if self.leaf:
            self.weights=torch.load(BASE/'444/bmf/leaf.pt',weights_only=True,map_location='cpu')['weights']

    def probs(self,x,opts):
        if not self.prior or len(opts)==1:
            return [1/len(opts)]*len(opts)
        self.parts['prior_calls']+=1
        return (self.net(graph(x,opts)).scores/CONFIG['temperature']).softmax(0).tolist()

    def evaluate(self,b):
        if b.done:
            return 0
        x=b.observe()
        if self.leaf:
            self.parts['leaf_calls']+=1
            h,=self.net.encode([graph(x,pool(x))])
            return max(0.,float(leaf_input(h)@self.weights))
        self.parts['full_rollouts']+=1
        remainder=0
        while not b.done:
            x,r,_=b.step(shortest(x))
            self.parts['rollout_steps']+=1
            remainder-=r
        return remainder

    def __call__(self,obs):
        opts=pool(obs)
        if len(opts)==1:
            return opts[0]
        root=Node()
        self.parts['trees']+=1
        for _ in range(CONFIG['iterations']):
            b=predict(obs)
            node=root
            path=[root]
            accrued=0
            for depth in range(self.depth):
                if b.done:
                    break
                a,node=node.select(b.observe(),self)
                path.append(node)
                _,r,_=b.step(a)
                self.parts['tree_steps']+=1
                accrued-=r
                if not node.n:
                    self.parts['expanded']+=1
                    break
            d=len(path)-1
            self.parts['max_depth']=max(self.parts['max_depth'],d)
            self.parts['iterations']+=1
            if node.value is None:
                # All paths score the same root cohort. Completed work stays in accrued.
                node.value=(accrued+self.evaluate(b))/len(obs.orders)
            for v in path:
                v.n+=1
                v.total+=node.value
        assert root.n==CONFIG['iterations'] and all(n.n for _,n in root.children.values())
        return min(root.children,key=lambda a:(round(root.children[a][1].total/root.children[a][1].n,10),a))

if __name__=='__main__':
    run(447,'trees',small(),list(CONFIG['variants']),Tree,workers=16)
    rows=read(BASE/'447/trees.csv')
    refs=[r for r in read(BASE/'442/first.csv') if r['n']=='100' and r['mode']=='A' and r['method']=='top2']
    learned=[r for r in read(BASE/'444/screen444.csv') if r['method']=='bmf']
    check(rows+refs+learned)
    for a in refs:
        tag='_'.join(a[k] for k in ('n','c','mode','seed'))
        ref=json.loads((BASE/'442/first'/f'{tag}_top2.json').read_text())
        rec=json.loads((BASE/'447/trees'/f'{tag}_roll1.json').read_text())
        assert ref['actions']==[r[:-1] for r in rec['actions']]
    for r in group(rows+refs+learned,('method',)):
        print(r,flush=True)
