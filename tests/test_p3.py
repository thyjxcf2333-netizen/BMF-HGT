import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("P3 requires PyTorch")
import torch
from src.env import Simulator, synthetic, rollout
from src.graph import build,shortlist
from src.models import BMFHGT
from src.learning.batch import Batch,objective,regret
from src.data.counterfactual import split_specs
from src.p2 import loss_terms


class TestBatch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(32)
        self.gs = []
        self.targets = []
        for n,w in ((10,4),(20,6),(30,8)):
            obs = Simulator(synthetic(n,w,4)).observe()
            pool = shortlist(obs)
            self.gs.append(build(obs,pool))
            self.targets.append(torch.tensor([rollout(obs,a)[0] for a in pool]))
        self.net = BMFHGT(hidden=16,heads=2,layers=2,dropout=0.)

    def test_batch_outputs_and_gradients(self):
        y = self.net(self.gs)
        loss = sum(v.scores.square().mean() for v in y)
        loss.backward()
        grads = {k:p.grad.clone() for k,p in self.net.named_parameters() if p.grad is not None}
        self.net.zero_grad()
        out = Batch(self.gs,"cpu")(self.net)
        torch.testing.assert_close(out.score[out.mask],torch.cat([v.scores for v in y]))
        torch.testing.assert_close(out.policy[out.mask],torch.cat([v.logits for v in y]))
        torch.testing.assert_close(out.value,torch.stack([v.state_value for v in y]))
        (out.score.masked_fill(~out.mask,0).square().sum(1)/out.mask.sum(1)).sum().backward()
        for k,p in self.net.named_parameters():
            if k in grads:
                torch.testing.assert_close(p.grad,grads[k],atol=1e-5,rtol=1e-4)

    def test_masked_loss(self):
        b = Batch(self.gs,"cpu")
        y = b(self.net)
        costs = torch.nn.utils.rnn.pad_sequence(self.targets,batch_first=True)
        loss = objective(y,costs,dict(unit=10,temperature=.5,rank_weight=.5))
        old = loss_terms(self.net(self.gs),[(x.mean()-x)/10 for x in self.targets],
                         dict(temperature=.5,ranking_weight=.5))
        torch.testing.assert_close(torch.stack(loss),old[:3])
        torch.testing.assert_close(regret(y.score,costs,y.mask).mean(),old[-1]*10)
        self.assertTrue((regret(y.score,costs,y.mask,2)<=regret(y.score,costs,y.mask)).all())

    def test_overlapping_splits_rejected(self):
        with self.assertRaises(ValueError):
            split_specs(dict(scales=[[10,4]],loads=[45],splits={
                "train":[1,4],"validation":[4,1],"test":[20,1]}))
