import unittest

from jso.dag import Task, Instance
from .bounds import floors
from .reference import K, timing
from .shared import read, OUT


class TimingChecks(unittest.TestCase):
    def test_chain_upload_overlaps_only_when_allowed(self):
        chain=([(K,K),(K,K)],[[],[0]],[[1],[]])
        for cores in (1,4):
            early=timing(chain,'id','early',cores)
            wait=timing(chain,'id','ready',cores)
            self.assertAlmostEqual(early['exit'],7/3)
            self.assertAlmostEqual(wait['exit'],8/3)
            self.assertAlmostEqual(early['upload_total'],4/3)

    def test_max_over_all_exits(self):
        graph=([(K,4*K),(K,K)],[[],[]],[[],[]])
        result=timing(graph,'id','early',4)
        self.assertAlmostEqual(result['exit'],11/3)
        self.assertAlmostEqual(result['last'],7/3)

    def test_optimistic_path_ignores_placement(self):
        ins=Instance(1,1,(Task(0,300000000,5,local=True),Task(0,600000000,1,((0,1),))))
        b=floors(ins)
        self.assertAlmostEqual(b['pool_ms'],900/13.2)
        self.assertAlmostEqual(b['floor_ms'],300)

    def test_published_local(self):
        rows=read(OUT/'local.csv')
        self.assertEqual(len(rows),7)
        for r in rows:
            self.assertGreater(float(r['local_floor_ms']),float(r['table_ms']))
            self.assertEqual(round(float(r['reconstruct']),2),float(r['table_ms']))

    def test_all_counterfactuals_present(self):
        rows=read(OUT/'remote_cases.csv')
        self.assertEqual(len(set(tuple(r[k] for k in ('n','order','release','cores','index'))
                                 for r in rows)),11200)
        self.assertEqual(len(read(OUT/'validation_cases.csv')),400)
        self.assertEqual(len(read(OUT/'pilot_bounds.csv')),30)
