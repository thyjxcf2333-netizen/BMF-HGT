import unittest
from dataclasses import fields, replace

from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("P2 requires PyTorch, use bash p2.sh test")

import torch

from src.env import CPU, Order, Plant, Scenario, Simulator, Task, route, shortest, synthetic
from src.graph import Graph, build, shortlist
from src.graph.build import ACTION_DIM, EDGE_DIM, NODE_DIM, DIRECTIONS
from src.models import BMFHGT, Output
from src.p2 import loss_terms
from src.models.bmf_hgt import Layout, segment_softmax


def example():
    plant = Plant((CPU(2),CPU(3)),(CPU(6),CPU(4)),1)
    orders = tuple(Order(i,0,i%2,route(12+i,7,4,10,9,2,1)) for i in range(4))
    return Simulator(Scenario(plant,orders))


def permute(g, order):
    inverse = order.argsort()
    shuffle = torch.randperm(len(g.rel))
    return replace(g, x=g.x[order], types=g.types[order], edges=inverse[g.edges[:,shuffle]],
                   attributes=g.attributes[shuffle], rel=g.rel[shuffle], endpoints=inverse[g.endpoints])


class GraphTests(unittest.TestCase):
    def test_typed_edges_and_occupancy(self):
        sim = example()
        s,_,_ = sim.step((0,0,0))
        g = build(s)
        self.assertEqual(g.x.shape,(27,NODE_DIM))
        self.assertEqual(g.types.unique().tolist(),list(range(6)))
        self.assertEqual(g.attributes.shape,(len(g.rel),EDGE_DIM))
        self.assertEqual(g.features.shape,(len(g.actions),ACTION_DIM))
        n = len(g.rel)//2
        self.assertTrue(torch.equal(g.edges[:,:n].flip(0),g.edges[:,n:]))
        self.assertTrue(torch.equal(g.rel[:n]+DIRECTIONS,g.rel[n:]))
        self.assertEqual((g.rel==12).sum(),1)
        self.assertEqual((g.rel==9).sum(),24)
        self.assertTrue((g.types[g.endpoints[:,0]]==0).all())
        self.assertTrue((g.types[g.endpoints[:,1]]==3).all())
        self.assertEqual(g.actions,tuple(s.actions()))
        self.assertEqual(shortlist(s)[0],shortest(s))

    def test_upload_queue_and_local_gain(self):
        sim = example()
        s,_,_ = sim.step((0,0,2))
        g = build(s,[(1,0,2)])
        self.assertEqual(g.features[0,3].item(),torch.tensor(.2).item())
        self.assertEqual((g.rel==12).sum(),0)
        # Local 5 vs. remote 2+3+1+2, no immediate gain.
        self.assertEqual(g.features[0,4],0)
        self.assertEqual(build(example().observe(),[(2,0,2)]).features[0,4].item(),
                         torch.tensor(.1).item())

    def test_hidden_future(self):
        plant = Plant((CPU(),),(CPU(),),1)
        visible = (Order(0,0,0,(Task("C",10),)),Order(1,2,0,(Task("C",5),)))
        def scenario(j,duration,factor):
            future = Order(j,j,0,(Task("C",duration),))
            e = Simulator(Scenario(plant,visible+(future,),((factor,),(factor,),(1000,))))
            s,_,_ = e.step((0,0,0))
            return build(s,shortlist(s))
        a,b = scenario(5,4,800),scenario(11,40,1800)
        for f in fields(Graph):
            self.assertEqual(a.actions,b.actions) if f.name=="actions" else torch.testing.assert_close(
                getattr(a,f.name),getattr(b,f.name),rtol=0,atol=0)
        net = BMFHGT().eval()
        torch.testing.assert_close(net(a).scores,net(b).scores,rtol=0,atol=0)

    def test_safety_and_mask(self):
        plant = Plant((CPU(),),(CPU(),),1)
        s = Simulator(Scenario(plant,(Order(4,0,0,(Task("C",2,local_only=True),)),))).observe()
        net = BMFHGT().eval()
        g = build(s, [(4,0,1),(4,0,0),(55,0,9)])
        out = net(g)
        self.assertEqual(out.topk().tolist(),[1])
        self.assertEqual(out.logits.softmax(0).tolist(),[0,1,0])
        self.assertEqual(net(build(s,[(4,0,1)])).topk().tolist(),[])
        with self.assertRaises(ValueError):
            build(s,[(4,0,0),(4,0,0)])
        with self.assertRaises(ValueError):
            build(s,[(4,0,False)])

    def test_terminal_and_nonstandard_dag(self):
        o = Order(7,0,0,(Task("C",1),Task("C",2,(0,)),Task("M",3,(0,1))))
        e = Simulator(Scenario(Plant((CPU(),),(),1),(o,)))
        while not e.done:
            s = e.observe()
            self.assertEqual(build(s).mask.tolist(),[True])
            e.step(shortest(s))
        out = BMFHGT()(build(e.observe()))
        self.assertEqual(out.scores.numel(),0)
        self.assertTrue(torch.isfinite(out.state_value))


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        self.net = BMFHGT(hidden=32,heads=4,layers=2,dropout=0,chunk_size=5).eval()
        self.s = example().observe()
        self.g = build(self.s)

    def test_segment_softmax(self):
        z = torch.randn(2,11,4)*100
        dst = torch.tensor([0,2,1,2,4,4,0,2,1,1,1])
        a = segment_softmax(z,dst,6)
        for node in dst.unique():
            torch.testing.assert_close(a[:,dst==node],z[:,dst==node].softmax(1))

    def test_value_target_direction(self):
        costs = torch.tensor([30., 22., 23.])
        target = (costs.mean()-costs)/10
        config = dict(temperature=.5,ranking_weight=.5)
        def loss(s):
            return loss_terms([Output(s,s,s.sum())],[target],config)
        self.assertEqual(target.argmax(),costs.argmin())
        self.assertEqual(loss(target)[-1],0)
        self.assertLess(loss(target)[0],loss(-target)[0])
        torch.testing.assert_close(loss(target),loss(target+2.0))

    def test_shared_encoding_and_gradient(self):
        counter = []
        handle = self.net.encoder[0].register_forward_hook(lambda *args: counter.append(1))
        y = self.net([self.g,self.g])
        handle.remove()
        self.assertEqual(counter,[1])
        self.assertEqual(y[0].scores.shape,(12,))
        self.assertEqual(y[0].logits.shape,(12,))
        self.assertEqual(y[0].state_value.shape,())
        loss = sum(o.scores.square().mean()+o.logits.square().mean()+o.state_value.square() for o in y)
        loss.backward()
        for name,p in self.net.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        for p in [self.net.markers.weight,self.net.feedback[1].gate.weight,
                  self.net.encoder[0].attention.mechanism.weight,
                  self.net.encoder[0].attention.keys,self.net.feedback[0].attention.messages]:
            self.assertGreater(p.grad.abs().sum(),0)

    def test_renumbering_nodes_and_edges(self):
        perm = torch.randperm(len(self.g.x))
        g = permute(self.g,perm)
        a,b = self.net.encode((self.g,g))
        torch.testing.assert_close(a[perm],b,atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(self.net(self.g).scores,self.net(g).scores)

    def test_batch_and_candidate_independence(self):
        e = Simulator(synthetic(10,4,99))
        other = build(e.observe())
        expected = self.net(self.g)
        a,b = self.net([other,self.g])
        torch.testing.assert_close(a.scores,self.net(other).scores)
        torch.testing.assert_close(expected.scores,b.scores)
        torch.testing.assert_close(expected.logits,b.logits)
        torch.testing.assert_close(expected.state_value,b.state_value)
        self.net.chunk_size = 1
        g = build(self.s,reversed(self.g.actions))
        torch.testing.assert_close(self.net(g).scores.flip(0),expected.scores)
        torch.testing.assert_close(self.net(build(self.s,[g.actions[0]])).scores,expected.scores[-1:])

    def test_injection_and_locality(self):
        g = self.g
        h, = self.net.encode([g])
        layout = Layout(g.types,g.edges,g.rel,g.attributes)
        query = torch.randn(1,32)
        delta = self.net.inject(query,g.endpoints[:1],len(h))
        active = (delta[0].abs().sum(-1)>0)
        self.assertEqual(set(active.nonzero().flatten().tolist()),set(g.endpoints[0].tolist()))
        layer = self.net.feedback[0]
        zero = torch.zeros_like(delta)
        self.assertTrue(torch.equal(zero,layer(layout,h,zero,query,"both",True)))
        for direction,select in [("forward",g.rel<DIRECTIONS),("reverse",g.rel>=DIRECTIONS)]:
            updated = layer(layout,h,delta,query,direction,True)
            changed = (updated-delta)[0].abs().sum(-1)>0
            reached = g.edges[1,select & active[g.edges[0]]]
            self.assertGreater(len(reached),0)
            self.assertEqual(set(changed.nonzero().flatten().tolist()),set(reached.tolist()))

    def test_ablations_and_configuration(self):
        with self.assertRaises(ValueError):
            BMFHGT(hidden=14,heads=4)
        original = self.net(self.g).scores
        for mode in ("forward","reverse","none"):
            self.net.direction = mode
            self.assertFalse(torch.allclose(original,self.net(self.g).scores))
        self.net.direction = "both"
        self.net.edge_features = False
        self.assertFalse(torch.allclose(original,self.net(self.g).scores))

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA device unavailable")
    def test_cpu_cuda_agreement(self):
        cpu = self.net(self.g)
        gpu = self.net.to("cuda")(self.g.to("cuda"))
        for field in ("scores","logits","state_value"):
            torch.testing.assert_close(getattr(cpu,field),getattr(gpu,field).cpu(),
                                       rtol=1e-4,atol=1e-5)
