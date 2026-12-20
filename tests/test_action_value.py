from dataclasses import replace
import unittest
from src.action_value.common import (CFG, OUT, WEIGHT, Active, actor, alternatives, choose,
    digest, read, scene, setup, targets, torch, visible, cases)
from src.action_value.learn import features, predictor
from src.action_value.closed import RULES, CLOSED
from src.action_value.evaluate import test_case as evaluate_case, flat
import csv


class ActionValueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()

    def test_no_peek(self):
        sc=scene(cases('holdout')[0])
        later=replace(sc,scale=(),orders=tuple(replace(o,arrival=o.arrival+200) if o.arrival>0 else o
                                               for o in sc.orders))
        net=actor()
        def observe(s):
            x=Active(s).observe()
            a=choose(net,x)
            opts=alternatives(x,a)
            self.assertGreater(len(opts),1)
            return a,features(x,opts,net),visible(net,x,opts)
        with torch.inference_mode():
            self.assertEqual(observe(sc),observe(later))

    def test_components(self):
        # F, ready waiting, uploaded waiting, M waiting, L waiting
        base={0:[13,3,4,1,0],1:[10,2,3,1,0]}
        edge={0:[11,9,7,3,1],1:[15,6,2,0,4]}
        self.assertEqual(targets(base,edge,0),[3,3/16,5,-2,3,-1])

    def test_weights_and_data_split(self):
        meta=read(OUT/'models/metadata.json')
        self.assertEqual(digest(WEIGHT),meta['actor'])
        self.assertEqual(len(set().union(*(cases(g) for g in ['train','holdout','closed']))),64)
        for m in CFG['variants']:
            self.assertEqual(digest(OUT/'models'/f'{m}.pt'),meta['weights'][m])
            predictor(m)

    def test_reproduce_one_case_per_method(self):
        s=cases('closed')[0]
        for r in run_readonly(s):
            self.assertEqual(r['case'],s)
        s=cases('holdout')[0]
        with (OUT/'holdout/predictions.csv').open() as f:
            expected=[r for r in csv.DictReader(f) if int(r['case'])==s]
        for row,ref in zip(evaluate_case(s),expected,strict=True):
            for k,v in flat(row).items():
                self.assertAlmostEqual(v,float(ref[k]),places=6)


def run_readonly(s):
    from src.action_value.closed import rank
    heads={m:predictor(m) for m in CFG['variants']}
    net=actor()
    for m in RULES:
        log=read(CLOSED/f'{s}_{m}.json')
        sim=Active(scene(s))
        with torch.inference_mode():
            for t,j,i,k,r in log['steps']:
                x=sim.observe()
                a=choose(net,x)
                opts=alternatives(x,a)
                if opts and m!='original':
                    scores=rank(m,x,opts,net,heads)
                    a=opts[min(range(len(opts)),key=lambda idx:(scores[idx],opts[idx]!=a,opts[idx].node))]
                assert list(a)==[j,i,k] and sim.step(a)[1]==r
        sim.check()
        yield log
