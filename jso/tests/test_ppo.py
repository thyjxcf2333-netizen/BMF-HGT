import unittest
import torch
from jso.ppo import setup,Trainer,rollout,penalty,gae
from jso.dag import P,generate
from jso.env import MEC
from jso.model import Policy,observation,batch
from .test_env import tiny,t
from jso.baselines import exact


class Network(unittest.TestCase):
    def setUp(self):
        setup()
        self.net=Policy()
        self.ins=tiny(t(local=True),t(),t(parents=((0,50000),(1,50000))))
        self.s=batch([observation(MEC(self.ins))])

    def test_padding(self):
        s={k:v.clone() for k,v in self.s.items()}
        for k,key in [('tm','tasks'),('um','users'),('sm','servers')]:
            s[key][~s[k]]=100.
        for a,b in zip(self.net(s),self.net(self.s)):
            torch.testing.assert_close(a,b)

    def test_masks_joint_and_ratio(self):
        for a,b in [(0,0),(1,1)]:
            action=torch.tensor([[a,b]])
            _,lp,_,entropy,pt,pn=self.net.decide(self.s,action)
            self.assertEqual(pt[0,2:].sum().item(),0)
            self.assertEqual(pn[0,1+(a==1):].sum().item(),0)
            self.assertTrue(torch.isfinite(entropy).all())
            torch.testing.assert_close(lp.exp(),pt[:,a]*pn[:,b])
            again=self.net.decide(self.s,action)[1]
            torch.testing.assert_close((again-lp).exp(),torch.ones_like(lp))
        with self.assertRaises(ValueError):
            self.net.decide(self.s,torch.tensor([[0,1]]))
        env,_=rollout(self.net,self.ins,False)
        self.assertGreaterEqual(env.info()['objective'],exact(self.ins)[0].info()['objective']-1e-12)

    def test_advantage(self):
        pairs=gae([1.,2.],[.3,.8])
        self.assertAlmostEqual(pairs[1][0],1.2)
        self.assertAlmostEqual(pairs[1][1],2.)
        self.assertAlmostEqual(pairs[0][1],1+P['gamma']*(.8+P['gae_lambda']*1.2))
        p=penalty(torch.tensor([1.,1.2,1.5]),torch.tensor([-1.]*3))
        self.assertTrue(0==p[0]<p[1]<p[2])

    def test_gradient_and_sync(self):
        tr=Trainer()
        _,path=rollout(tr.old,generate(420001,10),True)
        stats=tr.update(path)
        self.assertTrue(all(0<r['grad_norm']<float('inf') for r in stats))
        for a,b in zip(tr.policy.parameters(),tr.old.parameters()):
            self.assertIsNotNone(a.grad)
            torch.testing.assert_close(a,b)

    def test_multi(self):
        env,_=rollout(self.net,generate(420002,6,2,3),False)
        self.assertEqual(len(env.events),12)
