import unittest
from dataclasses import replace
from .common import (check,bank,LOADS,IDS,scene,Simulator,completed,EFT,N,CFG,read)
from .predict import historical,visible,branch,sample
from .experiment import actual,options


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        check()
        cls.h=bank()

    def test_ledger(self):
        self.assertEqual(len({r['signature'] for r in read('inputs')}),324)
        for l in LOADS:
            self.assertEqual(set(self.h[l]),set(IDS['development']))
            for i,orders in self.h[l].items():
                self.assertEqual(set(orders),set(scene(l,i).orders))

    def test_prediction_is_blind(self):
        for load in LOADS:
            sc=scene(load,IDS['development'][1])
            env=Simulator(sc)
            obs=env.observe()
            changed=tuple(replace(o,arrival=o.arrival+30,tasks=tuple(replace(t,work=t.work+5)
                          for t in o.tasks)) if o.arrival>obs.time else o for o in sc.orders)
            new=Simulator(replace(sc,orders=changed,scale=())).observe()
            self.assertEqual(obs,new)
            opts=options(obs,EFT(obs))
            self.assertEqual(historical(obs,opts,'verify',self.h[load]),historical(new,opts,'verify',self.h[load]))
            pred,_=historical(obs,opts,'verify',self.h[load])
            rev,_=historical(obs,opts[::-1],'verify',self.h[load])
            self.assertEqual(pred,[r[::-1] for r in rev])

    def test_rebuild_and_terminal_control(self):
        for load in LOADS:
            sc=scene(load,IDS['development'][2])
            env=Simulator(sc)
            while not env.done:
                obs=env.observe()
                a=EFT(obs)
                opts=options(obs,a)
                if len(opts)>1:
                    future=tuple(o for o in sc.orders if o.arrival>obs.time)
                    for b in opts:
                        cost,_=branch(obs,future,sc.scale,b)
                        self.assertEqual(cost,sum(actual(env,b)))
                    if not future:
                        self.assertEqual(historical(obs,opts,'late',self.h[load]),visible(obs,opts,'late',CFG['worlds']))
                    else:
                        block,i,d=sample(obs,self.h[load],'early',0)
                        self.assertTrue(all(x.arrival>obs.time for x in block))
                        self.assertEqual(len(set(o.id for o in obs.orders+block)),N)
                        self.assertIn(i,IDS['development'])
                env.step(a)
            completed(env)
