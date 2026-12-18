import unittest
import corpus85 as d


def sample(i,group,label=0):
    return dict(source='snli',split='train',group=group,index=i,label=label,
                a='The cat sleeps '+group,b='The cat sleeps '+group+' now' if i==5 else 'An animal rests '+str(i))


class Selection(unittest.TestCase):
    def test_isolation(self):
        rows = [sample(i,'image',i) for i in range(3)]+[sample(3,'image'),sample(4,'other'),sample(5,'last')]
        low,high,hold = d.select(rows,set(),set(),(1,1,1))
        self.assertEqual([r['index'] for r in low+high+hold],[4,5,0,1,2])
        for s,g in [({d.c.sentkey(rows[2]['b'])},set()),(set(),{('snli','image')})]:
            with self.assertRaises(ValueError):
                d.select(rows,s,g,(1,1,1))

    def test_split(self):
        with self.assertRaisesRegex(ValueError,'source'):
            d.select([dict(sample(0,'image'),split='test')],set(),set())

    def test_budget(self):
        for seed in 'ab':
            plan = d.schedule(seed)
            self.assertEqual(len(plan),1200)
            ids = [x for batch in plan for x in batch]
            self.assertEqual(len(set(ids)),19200)
            self.assertTrue(all(sum(12000<=j<16800 for j in row)==4 for row in plan))
            self.assertEqual(set(i for i in ids if i<16800),set(range(16800)))
