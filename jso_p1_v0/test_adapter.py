import unittest
import torch
from dataclasses import replace
from src.env import Simulator,Action
from src.env.audit import audit
from src.concurrency.dispatch import Dispatch
from jso.ppo import setup,penalty
from .policy import V0,encode,batch
from .train import legal,scaled
from .common import CFG,IDS,scene,check


class Adapter(unittest.TestCase):
    def setUp(self):
        setup()
        self.sc=scene(IDS['train'][0])

    def test_lock(self):
        check()
        self.assertEqual(len(set(sum(IDS.values(),[]))),176)

    def test_all_masks_reward_and_queues(self):
        for name in ('fcfs','heft'):
            sim=Simulator(self.sc)
            fn=Dispatch(name)
            rewards=[]
            while not sim.done:
                obs=sim.observe()
                state,actions=encode(obs)
                legal(state,actions,obs)
                _,r,_=sim.step(fn(obs))
                rewards.append(scaled(r))
            audit(sim)
            self.assertAlmostEqual(sum(rewards)*CFG['ticks'],-sim.mean_flow)

    def test_no_private_future(self):
        obs=Simulator(self.sc).observe()
        future=tuple(replace(o,arrival=o.arrival+100) if o.arrival>obs.time else o for o in self.sc.orders)
        other=Simulator(replace(self.sc,orders=future,scale=())).observe()
        s,a=encode(obs)
        v,b=encode(other)
        self.assertEqual(a,b)
        for k in s:
            self.assertTrue(torch.equal(s[k],v[k]))

    def test_soft_penalty_and_masks(self):
        obs=Simulator(self.sc).observe()
        state,actions=encode(obs)
        for plain in (True,False):
            net=V0(plain)
            s=batch([state])
            a,lp,v,ent,*extra=net.decide(s,greedy=True)
            self.assertIn(actions[a[0,0]][a[0,1]],set(obs.actions()))
            torch.testing.assert_close(lp,net.decide(s,a)[1])
            if not plain:
                pt,pn=extra
                torch.testing.assert_close(pt[0,a[0,0]]*pn[0,a[0,1]],lp[0].exp())
                self.assertEqual(float(pt[0,~state['task']].sum().detach()),0)
            (-lp+v.square()-.01*ent).mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
        torch.testing.assert_close(penalty(torch.tensor([1.,1.2]),torch.tensor([1.,-2.])),torch.tensor([0.,.2]))

    def test_local_only(self):
        obs=Simulator(self.sc).observe()
        o=obs.orders[0]
        changed=replace(o,tasks=(replace(o.tasks[0],local_only=True),*o.tasks[1:]))
        obs=replace(obs,orders=(changed,*obs.orders[1:]))
        s,actions=encode(obs)
        legal(s,actions,obs)
        self.assertEqual(actions[0],(Action(o.id,0,o.station),None,None))
