import unittest
from collections import Counter
from audit90 import strata, compare, challenge83, panel90
from corpus84 import overlap


class RoleAudit(unittest.TestCase):
    def test_isolation(self):
        rows = panel90.build()
        self.assertEqual(len(rows),3072)
        self.assertEqual(len({(r['a'],r['b']) for r in rows}),3072)
        def texts(batch):
            return {r[k] for r in batch for k in 'ab'}
        self.assertTrue(texts(rows).isdisjoint(texts(challenge83.build())))

    def test_balance(self):
        rows = panel90.build()
        flags = [h for h,_ in strata(rows,'control')]
        self.assertEqual(flags,[overlap(r) for r in rows])
        self.assertEqual(Counter(zip(flags,[r['label'] for r in rows])),
                         {(h,y):256+512*h for h in range(2) for y in range(3)})

    def test_open_world(self):
        for r in panel90.build():
            self.assertEqual(r['label']==1,r['role']=='reversed')
            if r['role']=='reversed':
                agent = r['b'].strip('.').split()[-1 if r['voice'] else 1]
                for clause in r['a'].strip('.').split('. '):
                    self.assertNotEqual(clause.split()[-1 if r['source_voice'] else 1],agent)
            else:
                j = r['order'] ^ int(r['role']=='second_actor')
                premise = r['a'].split('. ')[j]
                self.assertEqual(r['label'],2*((' not ' in premise)!=(' not ' in r['b'])))

    def test_role_alignment(self):
        rows = challenge83.build()
        tags = list(strata(rows,'challenge'))
        self.assertEqual(Counter(t[1] for h,t in tags if h),
                         dict(active_fact=768,passive_fact=768,wrong_actor=768))
        rows[0],rows[2] = rows[2],rows[0]
        with self.assertRaises(ValueError):
            list(strata(rows,'challenge'))

    def test_opposite_seed_only(self):
        parent = [(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)]
        peer = [(0.,8.,0.),(8.,0.,0.),(0.,0.,1.)]
        scores = {s:dict(parent=parent,mild=m,guarded=parent)
                  for s,m in [('a',parent),('b',peer)]}
        panel = ([0,1,2],[1]*3,scores)
        tags = [['high','reversed']]*3
        a,d = compare(panel,tags,'a')
        self.assertEqual(a['change'],dict(fixed=0,lost=2,delta=-2))
        self.assertEqual(d['complete_triplets'],dict(n=1,parent=1,calibrated=0))
        self.assertEqual(compare(panel,tags,'b')[0]['change']['lost'],0)
