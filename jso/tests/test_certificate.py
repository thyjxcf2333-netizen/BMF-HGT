from unittest import TestCase
from jso.dag import generate
from jso.baselines import exact
from jso.env import MEC
from jso.certify import bound,solve


class Certificates(TestCase):
    def test_bound(self):
        for seed in range(430000,430012):
            ins=generate(seed,5)
            full=exact(ins,prune=False)[0]
            certified=solve(ins)[0]
            value=full.info()['objective']
            self.assertAlmostEqual(value,certified.info()['objective'])
            s=MEC(ins)
            for e in full.events:
                self.assertLessEqual(bound(s),value+1e-10)
                s.step(e.task,e.node)
