from unittest import TestCase
import torch
from jso_p1_v1.train import collect
from .common import SEED,CFG,core,IDS,check
from .loss import terms,unpack,update
from .paired import simulate,target


class TestCredit(TestCase):
    @classmethod
    def setUpClass(cls):
        check()
        tr=core.make_agent('C',SEED)
        cls.rows,cls.samples=collect(tr.old,IDS['train'][:8],train=True)
        state=torch.random.get_rng_state()
        cls.data=simulate(tr.old,cls.rows,CFG['train_random'])
        assert torch.equal(state,torch.random.get_rng_state())

    def test_center(self):
        *_,prob=unpack(core.make_agent('C',SEED).old,self.samples)
        for field in ('gae','mc'):
            adv=target(self.rows,self.data,prob,field)
            self.assertTrue((adv*prob).sum(1).abs().max()<1e-6)
            self.assertTrue((adv[prob==0]==0).all())
            self.assertTrue((adv[(prob>0).sum(1)==1]==0).all())
            self.assertTrue(adv.abs().max()>0)
        with self.assertRaises(AssertionError):
            target(self.rows,self.data[1:],prob,'mc')

    def test_head_isolation(self):
        tr=core.make_agent('C',SEED)
        s,a,old,adv,_,prob=unpack(tr.old,self.samples)
        _,lp,_,_,pt,pn=tr.policy.decide(s,a)
        ga=target(self.rows,self.data,prob,'gae')
        t,n,_,_=terms(lp,pt,pn,a,old,adv,prob,ga)
        wt=tr.policy.task[0].weight
        wn=tr.policy.node[0].weight
        def grad(x,p):
            return torch.autograd.grad(x.mean(),p,retain_graph=True,allow_unused=True)[0]
        torch.testing.assert_close(grad(t,wt),grad((lp-old).exp()*adv,wt),atol=1e-7,rtol=1e-4)
        self.assertIsNone(grad(t,wn))
        self.assertIsNone(grad(n,wt))
        self.assertGreater(float(grad(n,wn).norm()),0)

    def test_independent_data_and_updates(self):
        self.assertFalse(set(IDS['test']+IDS['validation'])&set(sum(core.IDS.values(),[])))
        self.assertNotEqual(CFG['train_random'],CFG['audit_random'])
        for field in ('gae','mc'):
            tr=core.make_agent('C',SEED)
            logs=update(tr,self.rows,self.samples,self.data,field)
            self.assertEqual(len(logs),4)
            self.assertTrue(all(r['grad_norm']>0 for r in logs))
