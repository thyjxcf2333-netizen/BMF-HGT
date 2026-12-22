from unittest import TestCase
from collections import Counter
import torch
from .analysis import read,groups
from .experiment import network,core,setup,scene,Simulator,checked_flows,decide,legal,CASES
from .credit import draw


class TestFrozen(TestCase):
    def test_draw(self):
        self.assertEqual(draw([0.,.3,0.,.7],.299),1)
        self.assertEqual(draw([0.,.3,0.,.7],.30),3)

    def test_roles(self):
        states=read('states')
        self.assertEqual(len(states),96*64)
        for r in states:
            self.assertIn(r['chosen'],r['mask'])
            self.assertIn(r['eft'],r['mask'])
            self.assertAlmostEqual(sum(float(r[f'p{i}']) for i in range(3)),1,places=5)
        branches=groups(read('branches'),'load','case','step','suffix')
        for r in states:
            if len(r['mask'])<2:
                continue
            for rule in ['C','eft']:
                group=branches.pop((r['load'],r['case'],r['step'],rule))
                self.assertEqual(Counter(x['role'] for x in group),Counter(r['mask']))
        self.assertFalse(branches)

    @torch.inference_mode()
    def test_archived_deployment(self):
        setup()
        net=network(16)
        rows=[r for r in read('episodes') if r['rule']=='C']
        self.assertEqual(len(rows),len(CASES)*3)
        for r in rows:
            env=Simulator(scene(r['load'],int(r['case'])))
            for key in r['actions'].split('|'):
                s,opts=core.encode(env.observe(),'C')
                i,j=net.decide(core.batch([s]),greedy=True)[0][0].tolist()
                self.assertEqual(tuple(opts[i][j]),tuple(map(int,key.split('.'))))
                env.step(opts[i][j])
            self.assertEqual(checked_flows(env),list(map(int,r['flows'].split())))

    def test_all_streams(self):
        data=groups(read('sampled'),'case','step','role')
        self.assertEqual(len(data),1709)
        for rows in data.values():
            self.assertEqual([r['stream'] for r in rows],['0','1','2','3'])
            self.assertEqual(len(set(r['immediate'] for r in rows)),1)
