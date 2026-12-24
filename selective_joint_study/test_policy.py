import unittest
from dataclasses import replace
from .run import RULE
from .common import C,L,scene
from .policy import condition,decide
from src.env import Simulator
from joint_study.core import probe

class Tests(unittest.TestCase):
    def test_public(self):
        for l in L:
            sc=scene(l,C['pilot'][0])
            obs=Simulator(sc).observe()
            hidden=tuple(replace(o,arrival=o.arrival+20,tasks=tuple(replace(t,work=t.work+8)
               for t in o.tasks)) if o.arrival>obs.time else o for o in sc.orders)
            alt=Simulator(replace(sc,orders=hidden,scale=())).observe()
            self.assertEqual(obs,alt)
            self.assertEqual(probe(obs),probe(alt))
            self.assertEqual(condition(obs,*RULE),condition(alt,*RULE))
    def test_gate_before_sixteen(self):
        sc=scene('burst',C['pilot'][0])
        obs=Simulator(sc).observe()
        visible=tuple(replace(o,arrival=0) for o in sc.orders[:12])
        self.assertTrue(condition(replace(obs,time=2,orders=visible),*RULE)[0])
        self.assertFalse(condition(replace(obs,time=1,orders=visible),*RULE)[0])
        self.assertFalse(condition(replace(obs,time=2,orders=visible[:-1]),*RULE)[0])
