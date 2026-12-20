from dataclasses import replace
import unittest
import torch
from src.action_value.common import Active, actor, choose, setup
from src.lookahead.policy import Planner, candidates, sampled_worlds
from src.lookahead.run import scenario


class LookaheadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()
        cls.model=actor()
        cls.sc=scenario(('burst',564001))

    @torch.inference_mode()
    def test_visible_only(self):
        x=Active(self.sc).observe()
        altered=replace(self.sc,orders=tuple(replace(o,arrival=o.arrival+13)
                            if o.arrival>x.time else o for o in self.sc.orders),
                        scale=tuple(tuple(1100 for _ in row) for row in self.sc.scale))
        y=Active(altered).observe()
        self.assertEqual(x,y)
        for name in ('full','fast2','mc4'):
            a,i=Planner(name,self.model)(x)
            b,j=Planner(name,self.model)(y)
            self.assertEqual((a,i['values']),(b,j['values']))
            self.assertTrue(i['values'])

    @torch.inference_mode()
    def test_budget_and_cache(self):
        env=Active(self.sc)
        full=Planner('full',self.model)
        cache=Planner('cache',self.model)
        hits=0
        while not env.done:
            x=env.observe()
            a=choose(self.model,x)
            opts=candidates(x,a,2)
            self.assertTrue(not opts or (len(opts)==2 and a in opts))
            b,i=full(x)
            c,j=cache(x)
            self.assertEqual((b,i['values']),(c,j['values']))
            self.assertEqual(i['simulations'],j['simulations']+j['reused'])
            hits+=j['reused']
            self.assertEqual(a[:2],b[:2])
            env.step(b)
        self.assertGreater(hits,0)

    def test_sampling(self):
        x=Active(self.sc).observe()
        self.assertEqual(sampled_worlds(x,2,2),sampled_worlds(x,2,4)[:2])
        self.assertEqual(sampled_worlds(x,2,0),[None])
