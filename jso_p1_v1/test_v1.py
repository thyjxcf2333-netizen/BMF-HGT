from unittest import TestCase
from dataclasses import replace
import torch
from src.env import Simulator
from jso_p1_v0.train import legal
from .core import SEED,IDS,scene,encode,batch,make_agent,check
from .probe import rotate,logits


class TestHeads(TestCase):
    def setUp(self):
        self.sc=scene(IDS['train'][0])
        self.o=Simulator(self.sc).observe()

    def test_lock_and_future(self):
        check()
        orders=tuple(replace(o,arrival=o.arrival+120) if o.arrival>self.o.time else o for o in self.sc.orders)
        other=Simulator(replace(self.sc,orders=orders,scale=())).observe()
        s,a=encode(self.o,'C')
        t,b=encode(other,'C')
        self.assertEqual(a,b)
        self.assertTrue(all(torch.equal(s[k],t[k]) for k in s))

    def test_matched_parameters(self):
        nets=[make_agent(mode,SEED).policy for mode in ('V0','A','B','C')]
        weights=[net.state_dict() for net in nets]
        for key in weights[0]:
            if not key.startswith(('task.','node.')):
                self.assertTrue(all(torch.equal(w[key],weights[0][key]) for w in weights))
        for i,j,name in [(1,3,'task'),(2,3,'node'),(0,1,'node'),(0,2,'task')]:
            for a,b in zip(getattr(nets[i],name).parameters(),getattr(nets[j],name).parameters(),strict=True):
                self.assertTrue(torch.equal(a,b))

    def test_symmetry_and_gradient(self):
        for mode in ('A','B','C'):
            net=make_agent(mode,SEED).policy
            s,rows=encode(self.o,mode)
            legal(s,rows,self.o)
            n=len(rows)
            self.assertGreater(n,1)
            samples=batch([s,rotate(s,n,'task'),rotate(s,n,'node')])
            t,p=logits(net,samples)
            if mode in ('A','C'):
                torch.testing.assert_close(t[0,:n].roll(1),t[1,:n])
            if mode in ('B','C'):
                torch.testing.assert_close(p[0,:n].roll(1,0),p[1,:n])
                torch.testing.assert_close(p[0].roll(1,1),p[2])
            a,lp,v,e,pt,pn=net.decide(samples)
            idx=torch.arange(len(a))
            torch.testing.assert_close(lp.exp(),pt[idx,a[:,0]]*pn[idx,a[:,1]])
            torch.testing.assert_close(lp,net.decide(samples,a)[1])
            (-lp+v.square()-.01*e).mean().backward()
            self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all() for x in net.parameters()))

    def test_pair_scope(self):
        net=make_agent('C',SEED).policy
        s,actions=encode(self.o,'C')
        b=batch([s])
        t,p=logits(net,b)
        b['pair'][0,0,0,7]+=1
        t1,p1=logits(net,b)
        torch.testing.assert_close(t,t1)
        self.assertNotEqual(p[0,0,0].item(),p1[0,0,0].item())
        torch.testing.assert_close(p[0,1:],p1[0,1:])

    def test_training_batch(self):
        from .core import base
        from .train import collect
        width=base.CFG['episodes_per_update']
        self.assertEqual(width*16,len(IDS['train']))
        for m in ['V0','A','B','C']:
            agent=make_agent(m,SEED)
            _,samples=collect(agent.old,IDS['train'][:width],train=True)
            logs=agent.update(samples)
            self.assertEqual((len(samples),len(logs)),(512,4))
