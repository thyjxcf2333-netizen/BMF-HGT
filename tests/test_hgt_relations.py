import unittest
import torch

from src.env import shortest
from src.hgt_ppo.experiment import Active, CFG, generate
from src.hgt_ppo.graph import EDGE_CUTS, build
from src.hgt_ppo.model import JointHGT
from src.graph.build import DIRECTIONS


class RelationCuts(unittest.TestCase):
    def test_nodes_features_and_mask_preserved(self):
        torch.set_num_threads(1)
        env = Active(generate(seed=CFG['train_ids'][0], **CFG['scene']))
        while not env.done:
            obs = env.observe()
            ref = build(obs)
            for mode, removed in EDGE_CUTS.items():
                cut = build(obs, mode)
                keep = ~torch.isin(ref.rel % DIRECTIONS, torch.tensor(removed))
                self.assertFalse(keep.all())
                self.assertTrue(torch.equal(cut.edges, ref.edges[:,keep]))
                self.assertTrue(torch.equal(cut.rel, ref.rel[keep]))
                self.assertTrue(torch.equal(cut.attributes, ref.attributes[keep]))
                self.assertEqual(ref.actions, cut.actions)
                for field in ('types','x','mask','endpoints','features'):
                    self.assertTrue(torch.equal(getattr(ref,field),getattr(cut,field)))
            env.step(shortest(obs))

    def test_legal_distribution_with_isolated_resources(self):
        torch.manual_seed(CFG['seed'])
        torch.set_num_threads(1)
        obs = Active(generate(seed=CFG['train_ids'][0], **CFG['scene'])).observe()
        graphs = [build(obs,mode) for mode in EDGE_CUTS]
        pi, value = JointHGT(**CFG['model'])(graphs)
        self.assertTrue(torch.isfinite(value).all())
        self.assertTrue(torch.equal(pi.probs>0, torch.stack([g.mask for g in graphs])))
