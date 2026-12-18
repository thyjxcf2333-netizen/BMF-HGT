import unittest
from dataclasses import replace

import torch

from src.env import Action, CPU, Order, Plant, Scenario, Simulator, Task, shortest
from src.graph.build import DIRECTIONS
from src.hgt_ppo.experiment import CFG, generate
from src.hgt_ppo.graph import Node, Rel, VARIANTS, build
from src.hgt_ppo.model import JointHGT


class JointTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(CFG['seed'])

    def test_capacity_compatibility_dependency(self):
        plant = Plant((CPU(), CPU()), (CPU(), CPU()), 1)
        tasks = (Task('C', 3, (), local_only=True), Task('C', 4, (0,)))
        orders = (Order(0, 0, 0, tasks), Order(1, 0, 0, (Task('C', 4, (), 2, edges=(1,)),)),
                  Order(2, 0, 1, (Task('C', 4, (), 2),)))
        env = Simulator(Scenario(plant, orders))
        def allowed():
            g = build(env.observe())
            return {a for a, ok in zip(g.actions, g.mask) if ok}
        self.assertEqual(allowed(), {(0,0,0), (1,0,0), (1,0,3), (2,0,1), (2,0,2), (2,0,3)})
        env.step(Action(0,0,0))
        self.assertNotIn((1,0,0), allowed())
        env.step(Action(1,0,3))
        self.assertIn((2,0,3), allowed())  # upload does not reserve CPU execution
        env.step(Action(2,0,3))
        self.assertIn((0,1,0), allowed())
        self.assertNotIn((0,1,3), allowed())

    def test_variants_and_real_dispatch(self):
        env = Simulator(generate(seed=CFG['train_ids'][0], **CFG['scene']))
        seen = set()
        while not env.done:
            obs = env.observe()
            graph = build(obs)
            self.assertEqual(set(graph.types.tolist()), set(Node))
            seen.update((graph.rel % DIRECTIONS).tolist())
            for variant, removed, rels in [('no_m', Node.MACHINE, range(5,9)),
                                           ('no_l', Node.AGV, range(9,13))]:
                g = build(obs, variant)
                self.assertNotIn(removed, g.types.tolist())
                self.assertFalse(set(rels) & set((g.rel % DIRECTIONS).tolist()))
                self.assertEqual(graph.actions, g.actions)
                self.assertTrue(torch.equal(graph.mask, g.mask))
                keep = graph.types != removed
                self.assertTrue(torch.equal(graph.x[keep], g.x))
                self.assertTrue(torch.equal(graph.features, g.features))
            indices = graph.rel == Rel.DISPATCHED
            actual = [r.resource for r in obs.tasks if r.kind == 'L' and r.resource is not None]
            pool = (graph.types == Node.AGV).nonzero().flatten().tolist()
            self.assertEqual(graph.edges[1, indices].tolist(), [pool[k] for k in actual])
            env.step(shortest(obs))
        self.assertEqual(seen, set(Rel))

    def test_no_future_information(self):
        sc = generate(seed=CFG['train_ids'][0], **CFG['scene'])
        altered = replace(sc, orders=tuple(replace(o, arrival=o.arrival+99) if o.arrival else o
                                           for o in sc.orders), scale=())
        a, b = (build(Simulator(x).observe()) for x in (sc, altered))
        for field, x in vars(a).items():
            y = getattr(b, field)
            self.assertTrue(torch.equal(x,y) if torch.is_tensor(x) else x == y)

    def test_joint_batch_and_gradient(self):
        env = Simulator(generate(seed=CFG['train_ids'][0], **CFG['scene']))
        graphs = [build(env.observe())]
        while len(env.observe().orders) == len(set(a.order for a in graphs[0].actions)):
            env.step(shortest(env.observe()))
        graphs.append(build(env.observe()))
        net = JointHGT(**CFG['model'])
        dist, value = net(graphs)
        for i, graph in enumerate(graphs):
            n = len(graph.actions)
            self.assertTrue(torch.equal(dist.probs[i,:n] > 0, graph.mask))
            self.assertTrue((dist.probs[i,n:] == 0).all())
            indiv, v = net([graph])
            torch.testing.assert_close(indiv.probs[0], dist.probs[i,:n])
            torch.testing.assert_close(v[0], value[i])
        (-dist.log_prob(dist.sample()).mean() + value.square().mean()).backward()
        for part in (net.encoder, net.actor, net.critic):
            self.assertGreater(sum(p.grad.abs().sum() for p in part.parameters()), 0)


if __name__ == '__main__':
    unittest.main()
