"""Regression tests on the archived single-seed diagnostic study."""
import unittest
from src.ppo_diagnosis.common import (CFG, DATA, HIST, MODES, VALID, net_at, read, restore, setup, torch)
from src.ppo_diagnosis.results import records


class TestUpdateAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()

    def test_frozen_and_joint(self):
        init=net_at('joint',0).state_dict()
        frozen=net_at('frozen',8).state_dict()
        actual=net_at('joint',8).state_dict()
        old=restore(HIST/'pilot/train/full.pt','full').state_dict()
        start=net_at('frozen',0).state_dict()
        for n,v in init.items():
            self.assertTrue(torch.equal(actual[n],old[n]))
            self.assertTrue(torch.equal(v,start[n]))
            if not n.startswith(('actor.', 'critic.')):
                self.assertTrue(torch.equal(v,frozen[n]))
        self.assertFalse(torch.equal(init['actor.0.weight'],frozen['actor.0.weight']))

    def test_foreign_cases_and_gae(self):
        self.assertFalse(set(VALID)&set(CFG['train_ids']+CFG['test_ids']+list(range(532001,532017))))
        for mode in MODES:
            rows=records(f'train/{mode}_steps.csv')
            self.assertEqual(len(rows),1024)
            for s in CFG['train_ids']:
                path=[x for x in rows if int(x['case'])==s]
                self.assertEqual(len(path),64)
                # Independent forward sum of n-step TD errors, terminal bootstrap zero.
                for i,x in enumerate(path):
                    total=sum(float(y['td'])*CFG['ppo']['gae']**k for k,y in enumerate(path[i:]))
                    self.assertAlmostEqual(float(x['adv']),total,places=9)
                    self.assertAlmostEqual(float(x['mc']),sum(float(y['reward']) for y in path[i:]))

    def test_switches_and_masks(self):
        for case in VALID:
            v=read(DATA/'validation'/f'{case}.json')
            a=read(DATA/'forks'/f'val_{case}.json')
            b=read(DATA/'reverse'/f'{case}.json')
            self.assertEqual(len(v['logs']),38)
            for r in v['probes']:
                self.assertEqual(len(r['probs']),r['legal'])
                self.assertAlmostEqual(sum(r['probs']),1.)
                self.assertGreater(min(r['probs']),0.)
            self.assertEqual(a['changes'][0]['old_then_final']['flow'],b[0]['after']['flow'])
            for rows in [a['changes'],b]:
                self.assertEqual(sum(x['delta'] for x in rows),a['final']-a['initial'])
