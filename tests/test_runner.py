import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.env import CPU, Order, Plant, Scenario, Simulator, Task, rollout, shortest, synthetic
from src.env.__main__ import run
from src.env.audit import audit


class Runner(unittest.TestCase):
    def test_two_policies_identical_inputs_and_no_overwrite(self):
        config = dict(scales=[[5,2]],loads=[100],seeds=[52],policies=["local_first","shortest"],parameters={})
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/"small"
            with redirect_stdout(io.StringIO()):
                run(config,out)
            with (out/"summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]["scenario_sha256"],rows[1]["scenario_sha256"])
            self.assertEqual(rows[0]["policy"],"local_first")
            self.assertEqual(rows[0]["tasks"],"25")
            self.assertTrue((out/"SUCCESS").exists())
            with self.assertRaises(FileExistsError):
                run(config,out)

    def test_mask_and_policy_inputs(self):
        env = Simulator(synthetic(1,2,8))
        s = env.observe()
        self.assertEqual(s.action_mask([(0,0,0),(0,0,1),(0,0,2),(0,3,0)]),
                         (True,False,True,False))
        self.assertEqual(tuple(s.actions()), env.feasible_actions(s))

    def test_all_visible_prediction_equals_deterministic_execution(self):
        plant = Plant((CPU(),CPU()),(CPU(3),),2)
        orders = tuple(Order(j,0,j%2,(Task("C",8,(),1,3),Task("L",3,(0,)),
                                      Task("M",5,(0,)),Task("C",4,(1,2),1,2)))
                       for j in range(8))
        env = Simulator(Scenario(plant,orders))
        branches = []
        while not env.done:
            s = env.observe()
            a = shortest(s)
            branches.append(rollout(s,a))
            env.step(a)
        audit(env)
        for result in branches:
            self.assertEqual(result,(env.mean_flow,env.observe().tasks))

    def test_jitter_and_load_have_independent_streams(self):
        a = synthetic(30,6,12,load=45)
        b = synthetic(30,6,12,load=250)
        self.assertEqual(a.scale,b.scale)
        self.assertEqual([o.tasks for o in a.orders],[o.tasks for o in b.orders])
        self.assertLess(sum(o.arrival for o in b.orders),sum(o.arrival for o in a.orders))
        self.assertTrue(all(850<=v<=1150 for row in a.scale for v in row))
