import unittest
from dataclasses import replace
from random import Random

from src.env import (CPU, Order, Plant, Scenario, Simulator, Task, legacy,
                     rollout, route, shortest, synthetic)
from src.env.audit import audit

PLANT = Plant((CPU(),), (CPU(),), 1)


def single(j, at, work, up=0, down=0):
    return Order(j, at, 0, (Task("C", work, (), up, down),))


def finish(env):
    reward = 0
    while not env.done:
        _,r,_ = env.step(shortest(env.observe()))
        reward += r
    audit(env)
    return reward


class Events(unittest.TestCase):
    def test_transfer_overlap_fifo_and_reward(self):
        # Two uploads end at t=2. CPU runs [2,5), [5,7), while the
        # first result is still downloading until t=10.
        env = Simulator(Scenario(PLANT,(single(0,0,3,2,5),single(1,0,2,2,1))))
        s,r,d = env.step((1,0,1))
        self.assertEqual((s.time,r,d),(0,0,False))
        self.assertIn((0,0,1), env.feasible_actions())
        s,r,d = env.step((0,0,1))
        self.assertEqual((s.time,r,d),(10,-18,True))
        self.assertEqual([(t.uploaded,t.start,t.end,t.done) for t in s.tasks],
                         [(2,2,5,10),(2,5,7,8)])
        self.assertEqual(env.mean_flow,9)
        audit(env)
        with self.assertRaises(RuntimeError):
            env.step((0,0,0))

    def test_no_cpu_reservation_and_busy_mask(self):
        env = Simulator(Scenario(PLANT, (single(0,0,2,4), single(1,1,5), single(2,2,3))))
        s,_,_ = env.step((0,0,1))
        self.assertEqual(s.time,1)
        self.assertIn((1,0,1), tuple(s.actions()))
        s,_,_ = env.step((1,0,1))
        self.assertEqual(tuple(s.actions()), ((2,0,0),))
        self.assertEqual(s.tasks[1].end,None)
        finish(env)
        self.assertEqual(env.observe().tasks[0].start,6)

    def test_chain_and_local_safety(self):
        tasks = (Task("C",2,(),11,12,True),Task("M",5,(0,)),Task("L",7,(0,)),
                 Task("C",4,(1,2),edges=()),Task("L",2,(3,)),Task("M",3,(3,)))
        env = Simulator(Scenario(PLANT,(Order(3,4,0,tasks),)))
        s = env.observe()
        for illegal in ((3,0,1),(3,3,0),(4,0,0),(3,0,-1),(3,1,0)):
            with self.assertRaises(ValueError):
                env.step(illegal)
            self.assertEqual(s,env.observe())
        s,r,_ = env.step((3,0,0))
        self.assertEqual((s.time,r), (13,-9))
        self.assertEqual(tuple(s.actions()),((3,3,0),))
        self.assertEqual(s.tasks[0].done,6)
        self.assertEqual(finish(env),-7)
        self.assertEqual(env.time,20)

    def test_agv_and_machine_competition(self):
        tasks = (Task("C",1),Task("M",3,(0,)),Task("L",2,(0,)))
        env = Simulator(Scenario(PLANT,tuple(Order(j,0,0,tasks) for j in (1,0))))
        env.step((1,0,0))
        s,_,_ = env.step((0,0,1))
        self.assertEqual([r.start for r in s.tasks],[0,1,1,0,4,3])
        audit(env)

    def test_bandwidth_and_heterogeneity(self):
        plant = Plant((CPU(2),), (CPU(4,1,3,5,2),CPU()),1)
        t = Task("C",9,(),8,2,edges=(0,))
        self.assertEqual(plant.timing(t,0),(0,5,0))
        self.assertEqual(plant.timing(t,1),(5,4,3))
        env = Simulator(Scenario(plant,(Order(0,0,0,(t,)),)))
        self.assertEqual(env.feasible_actions(), ((0,0,0),(0,0,1)))
        self.assertEqual(env.step((0,0,1))[1],-12)
        audit(env)

    def test_empty_gap_and_downstream_release(self):
        env = Simulator(Scenario(PLANT,(Order(0,5,0,route(3,4,6,2,5,2,3)),single(1,50,2))))
        s,r,_ = env.step((0,0,1))
        self.assertEqual((s.time,r),(19,-14))
        self.assertEqual((s.tasks[1].start,s.tasks[2].start),(13,13))
        s,r,_ = env.step((0,3,0))
        self.assertEqual((s.time,r),(50,-7))
        self.assertEqual(finish(env),-2)

    def test_physical_only(self):
        env = Simulator(Scenario(PLANT,(Order(2,3,0,(Task("M",3),Task("L",5))),)))
        self.assertTrue(env.done)
        self.assertEqual(env.total_reward,-5)
        audit(env)

    def test_invalid_input(self):
        for make in (lambda: CPU(0), lambda: Task("C",0), lambda: Task("C",1,(-1,)),
                     lambda: Order(0,0,0,(Task("M",2,(0,)),)),
                     lambda: synthetic(20,2,1,jitter=1000), lambda: Plant((CPU(),),(),0),
                     lambda: Scenario(PLANT,(single(0,1,1),single(0,2,3)))):
            with self.assertRaises(ValueError):
                make()


class Information(unittest.TestCase):
    def test_hidden_arrivals_and_unknown_durations(self):
        visible = (single(1,0,10),single(2,4,3,1))
        a = Simulator(Scenario(PLANT, visible+(single(3,5,2),), ((800,),(900,),(900,))))
        b = Simulator(Scenario(PLANT, visible+(single(8,90,50),), ((2000,),(1200,),(800,))))
        for env in (a,b):
            env.step((1,0,0))
        x,y = a.observe(),b.observe()
        self.assertEqual(x,y)
        self.assertEqual(len(x.orders),2)
        self.assertEqual(a.feasible_actions(), b.feasible_actions())
        self.assertEqual(shortest(x),shortest(y))
        self.assertEqual(rollout(x,shortest(x)),rollout(y,shortest(y)))
        self.assertEqual(rollout(x,shortest(x))[0],7)
        self.assertEqual(a.observe(),x)
        finish(a)
        finish(b)
        self.assertNotEqual(a.flow_times[1],b.flow_times[1])

    def test_branch_reconstruction(self):
        orders = (single(0,0,7,1,3), single(1,0,3,2,1), single(2,0,2,5,1),
                  single(3,0,1,0,8),single(4,0,4,4,2),single(5,0,1))
        env = Simulator(Scenario(PLANT, orders))
        for j in (0,1,2,4):
            env.step((j,0,1))
        env.step((3,0,0))
        # At t=0 the last job can still select the edge.
        s = env.observe()
        cost,rows = rollout(s,(5,0,1))
        env.step((5,0,1))
        self.assertEqual((cost,rows),(env.mean_flow,env.observe().tasks))
        audit(env)

    def test_branch_midflight_and_overdue(self):
        orders = (single(0,0,1,1,6),single(1,0,6,2),single(2,0,1,3),
                  single(3,0,2,6),single(4,4,2))
        env = Simulator(Scenario(PLANT,orders))
        for j in range(4):
            env.step((j,0,1))
        s = env.observe()
        self.assertEqual(s.time,4)
        self.assertIsNone(s.tasks[0].done)
        self.assertIsNone(s.tasks[2].start)
        self.assertIsNone(s.tasks[3].uploaded)
        cost,rows = rollout(s,(4,0,0))
        env.step((4,0,0))
        self.assertEqual((cost,rows),(env.mean_flow,env.observe().tasks))
        branch = Simulator.predict(s,((1000,),(100,),(1000,),(1000,),(1000,)))
        finish(branch)
        self.assertEqual(branch.observe().tasks[1].end,5)

    def test_reproducible_and_scalable(self):
        for n in (30,60,120,180):
            a = Simulator(synthetic(n,8,19,load=200))
            b = Simulator(synthetic(n,8,19,load=200))
            self.assertEqual(finish(a),finish(b))
            self.assertEqual(a.observe(),b.observe())


class Legacy(unittest.TestCase):
    def test_reference_actions_and_task_times(self):
        import importlib.util
        from pathlib import Path
        import numpy as np
        file = next(Path(__file__).resolve().parents[1].glob("BMF*/BMF*V2.1/legacy/probe4343.py"))
        spec = importlib.util.spec_from_file_location("reference",file)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        for n,w in ((10,4),(30,8),(60,16),(120,32)):
            for seed in range(3):
                e = ref.Env(n,w,seed)
                e.arr = np.random.default_rng(seed+991).integers(0,max(2,int(n/[.7,1,1.5][seed%3])),n)
                env = Simulator(legacy(e))
                s = e.start()
                rng = Random(seed)
                for _ in range(2*n):
                    while not e.actions(s):
                        s = e.advance(s)
                    self.assertEqual(env.time,s[0])
                    self.assertEqual(env.feasible_actions(),tuple(e.actions(s)))
                    a = rng.choice(e.actions(s))
                    s = e.step(s,a)
                    env.step(a)
                while min(s[1][4::5]) < 0:
                    s = e.advance(s)
                audit(env)
                self.assertEqual(tuple(t.done for t in env.observe().tasks), s[1])
                self.assertEqual(env.time,max(s[1]))


if __name__ == "__main__":
    unittest.main()
