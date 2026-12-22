from dataclasses import replace
import unittest
from .base import (LOADS,IDS,CFG,Simulator,EFT,options,features,plan,trigger,
                   scene,visible_work,check,read,meta,completed)
from .closed import decide,uniforms


class Tests(unittest.TestCase):
    def test_split(self):
        check()
        self.assertFalse(set(IDS['dev'])&set(IDS['test']))
        self.assertEqual(len(set(r['signature'] for r in read('inputs'))),240)
        self.assertTrue(all(int(r['case']) in IDS['dev'] for r in read('dev_labels')))

    def test_future_blind(self):
        rule=meta('freeze')['rule']
        for load in LOADS:
            sc=scene(load,IDS['dev'][0])
            obs=Simulator(sc).observe()
            other=replace(sc,orders=tuple(replace(o,arrival=o.arrival+55) if o.arrival>obs.time
                                           else o for o in sc.orders),scale=())
            obs2=Simulator(other).observe()
            self.assertEqual(obs,obs2)
            for m in 'ABCD':
                output=[decide(x,m,rule,meta('freeze')['rates'][load],0.32) for x in (obs,obs2)]
                self.assertEqual([r[:4]+r[5:] for r in output][0],output[1][:4]+output[1][5:])

    def test_common_planner(self):
        for load in LOADS:
            env=Simulator(scene(load,IDS['dev'][1]))
            while not env.done:
                obs=env.observe()
                a=EFT(obs)
                opts=options(obs,a)
                if len(opts)>1:
                    pred=features(obs,a,opts)
                    self.assertEqual(pred['remaining'],visible_work(obs))
                    b,steps,scores=plan(obs,a,opts)
                    self.assertIn(b,opts)
                    self.assertEqual(steps,len(opts)*pred['remaining'])
                    full={f'{n}-{i}':1 for n in [2,3] for i in range(4)}
                    for m in 'BCD':
                        res=decide(obs,m,{'op':'and','tests':[['work',0,True]]},full,.5)
                        self.assertEqual((res[0],res[1],res[3],res[5]),(a,b,steps,scores))
                env.step(a)
            completed(env)

    def test_random_strata(self):
        n=CFG['random_repeats']
        for col in zip(*(uniforms(IDS['dev'][0],r) for r in range(n))):
            self.assertEqual(sorted(int(x*n) for x in col),list(range(n)))

    def test_frozen_rule(self):
        rule=meta('freeze')['rule']
        for load in LOADS:
            rows=[r for r in read('dev_labels') if r['load']==load]
            selected=[r for r in rows if trigger({k:int(r[k]) for k in CFG['risk']['cuts']},rule)]
            self.assertTrue(.20<=len(selected)/len(rows)<=.45)
            def cost(data):
                return sum(int(r['alternatives'])*int(r['remaining']) for r in data)
            self.assertLessEqual(cost(selected)/cost(rows),.5)
