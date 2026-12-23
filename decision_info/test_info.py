import unittest
from dataclasses import replace
from .study import Simulator,scene,options,blocks,CFG,GROUPS,EFT,ids,LOADS,manifest


class Visible(unittest.TestCase):
    def test_new(self):
        self.assertEqual(len(manifest()),416)

    def test_hidden(self):
        for l in LOADS:
            sc=scene(l,ids('train')[0])
            obs=Simulator(sc).observe()
            orders=tuple(o if o.arrival<=obs.time else replace(o,arrival=o.arrival+55,
                tasks=tuple(replace(t,work=t.work+13) for t in o.tasks)) for o in sc.orders)
            other=Simulator(replace(sc,orders=orders,scale=())).observe()
            a=EFT(obs)
            self.assertEqual(obs,other)
            self.assertEqual(blocks(obs,a,options(obs,a),'TRM'),blocks(other,a,options(other,a),'TRM'))

    def test_mask(self):
        for l in LOADS:
            env=Simulator(scene(l,ids('train')[1]))
            while not env.done:
                obs=env.observe()
                a=EFT(obs)
                opts=options(obs,a)
                full=blocks(obs,a,opts,'TRM')
                for mask in GROUPS.values():
                    reduced=blocks(obs,a,list(reversed(opts)),mask)
                    for b in opts:
                        self.assertEqual(reduced[b],{k:v for k,v in full[b].items() if k[0] in mask})
                env.step(a)
