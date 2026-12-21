"""Hand calculations with 1 ms upload, 1 ms download, 1 ms compute."""
from unittest import TestCase
from jso.dag import Instance, Task
from .remote import measure
from .mapping import bounds
from .common import K, OUT, read


def chain(local):
    return Instance(1,1,tuple(Task(0,1200000 if v else 3000000,12000,
               ((i-1,12000),) if i else (),v,12000) for i,v in enumerate(local)))


class Calendar(TestCase):
    def test_ready_and_prefetch(self):
        ins=chain([False,False])
        s,r=measure(ins)
        self.assertAlmostEqual(r['ms'],5)
        self.assertEqual(r['dependency_j'],0)
        self.assertAlmostEqual(r['energy_j'],.001*(2*1.258+1.181))
        self.assertAlmostEqual(measure(ins,early=True)[1]['ms'],4)

    def test_two_directions(self):
        ins=chain([True,False,True])
        s,r=measure(ins)
        # Local done at 1. UL parent and own input overlap to 2.
        # ES finishes at 3, dependency received at 4, local done at 5.
        self.assertAlmostEqual(r['ms'],5)
        self.assertAlmostEqual(r['dependency_j'],.001*(1.258+1.181))
        self.assertAlmostEqual(r['energy_j'],.001*(2*21.6+2*1.258+1.181))
        self.assertAlmostEqual(measure(ins,shared=True)[1]['ms'],6)
        self.assertEqual(r['return_j'],0)

    def test_simultaneous_downlinks(self):
        ins=Instance(1,1,(Task(0,6000000,12000,result=12000),
                          Task(0,3000000,12000,result=12000)))
        self.assertAlmostEqual(measure(ins)[1]['ms'],4)
        self.assertAlmostEqual(measure(ins,serial=True)[1]['ms'],5)

    def test_bound_chain(self):
        g=([(K,K),(K,K)],[[],[0]],[[1],[]])
        self.assertAlmostEqual(bounds(g)['ready_floor_ms'],8/3)

    def test_all_aggregates(self):
        graphs=read(OUT/'fields.csv')
        self.assertEqual(len(graphs),700)
        self.assertEqual(sum(int(r['tasks_match']) for r in graphs),17500)
        self.assertEqual(sum(int(r['edges_match']) for r in graphs),29041)
        self.assertEqual(len(read(OUT/'cases.csv')),8400)
        for x in read(OUT/'necessary.csv'):
            self.assertGreater(float(x['simple_floor_ms']),float(x['table_ms']))
            self.assertLess(float(x['energy_upper_j']),float(x['fig4_remote_j'])-.02)
