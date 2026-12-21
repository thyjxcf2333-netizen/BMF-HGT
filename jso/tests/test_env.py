import unittest
from jso.dag import Task,Instance,generate
from jso.env import MEC
from jso.baselines import RULES,play,rule,exact


def tiny(*jobs,users=1,servers=1):
    return Instance(users,servers,jobs)


def t(u=0,parents=(),local=False,bits=120000):
    return Task(u,300000000,bits,parents,local,240000)


class Mechanics(unittest.TestCase):
    def test_one(self):
        env=MEC(tiny(t()))
        _,r,done,info=env.step(0,0)
        self.assertTrue(done)
        self.assertAlmostEqual(info['latency_s'][0],.25)
        self.assertAlmostEqual(info['energy_j'][0],5.4)
        self.assertAlmostEqual(r,-1.)
        env.reset(tiny(t()))
        _,r,_,z=env.step(0,1)
        self.assertAlmostEqual(z['latency_s'][0],.13)
        self.assertAlmostEqual(z['energy_j'][0],.01*1.258+.02*1.181)
        self.assertAlmostEqual(r,-.5*(.11/.25+z['energy_j'][0]/5.4))
        self.assertAlmostEqual(env.audit(),.04)

    def test_path(self):
        ins=tiny(t(),t(parents=((0,120000),)),t(parents=((1,250000),)),
                 t(parents=((2,120000),),local=True),servers=2)
        env=MEC(ins)
        with self.assertRaises(ValueError):
            env.step(1,0)
        env.step(0,0)
        with self.assertRaises(ValueError):
            env.step(0,0)
        env.step(1,1)
        env.step(2,2)
        with self.assertRaises(ValueError):
            env.step(3,2)
        env.step(3,0)
        self.assertAlmostEqual(env.at[1].start,.26)
        self.assertAlmostEqual(env.at[2].start,.37)
        self.assertAlmostEqual(env.at[2].dependency_j,0)
        self.assertAlmostEqual(env.at[3].start,.48)
        self.assertAlmostEqual(env.energy[0],10.8+.03*1.258+.01*1.181)
        env.audit()

    def test_fork_and_merge(self):
        ins=tiny(t(),t(parents=((0,120000),)),t(parents=((0,120000),)),
                 t(parents=((1,120000),(2,120000))))
        env=MEC(ins)
        env.step(0,0)
        self.assertEqual(env.ready(),[1,2])
        env.step(1,1)
        env.step(2,1)
        self.assertAlmostEqual(env.at[2].arrival,.27)
        env.step(3,0)
        self.assertAlmostEqual(env.at[3].start,.38)
        env.audit()
        other=MEC(ins,'scheduled')
        other.step(0,0)
        self.assertEqual(other.now,0)
        self.assertAlmostEqual(other.preview(1,1).arrival,.01)

    def test_core_contention(self):
        env=MEC(tiny(*(t(i) for i in range(5)),users=5))
        play(env,rule(env,'Remote'))
        self.assertEqual([e.core for e in env.events],[0,1,2,3,0])
        for e in env.events[:4]:
            self.assertAlmostEqual(e.start,.01)
        self.assertAlmostEqual(env.at[4].start,.11)

    def test_replay(self):
        for s in range(20):
            ins=generate(410000+s,8,3,2)
            self.assertEqual(ins,Instance.decode(ins.encode()))
            self.assertEqual(ins,generate(410000+s,8,3,2))
            a=MEC(ins)
            play(a,rule(a,'Local'))
            self.assertAlmostEqual(a.info()['objective'],1.)
            from random import Random
            rng=Random(s)
            b=MEC(ins)
            c=MEC(ins)
            while not b.done:
                i=rng.choice(b.ready())
                m=rng.choice(b.nodes(i))
                self.assertEqual(b.step(i,m),c.step(i,m))
            b.audit()

    def test_exact(self):
        ins=tiny(t(),t(),t(parents=((0,50000),(1,50000))))
        best,n=exact(ins,prune=False)
        self.assertEqual(n,1+4+8+16)
        self.assertEqual(best.info()['objective'],exact(ins)[0].info()['objective'])
        self.assertIsNone(exact(ins,limit=1)[0])
        for name in RULES:
            env=MEC(ins)
            play(env,rule(env,name))
            self.assertGreaterEqual(env.info()['objective'],best.info()['objective']-1e-12)

    def test_invalid_dag(self):
        with self.assertRaises(ValueError):
            tiny(t(parents=((0,1),)))
