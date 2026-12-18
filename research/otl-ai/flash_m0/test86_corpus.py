import unittest
import corpus86 as d


class Matched(unittest.TestCase):
    def test_coverage(self):
        for seed in 'ab':
            rows = d.schedule(seed)
            self.assertEqual(len(rows),1200)
            self.assertEqual(len(set(sum(rows,[]))),19200)
            self.assertEqual(sorted(i for row in rows for i in row[:3]),list(range(16800,20400)))
            for row in rows:
                self.assertEqual(row[:3],list(range(row[0],row[0]+3)))
                self.assertEqual(row[0]%3,0)
                self.assertTrue(all(0<=i<12000 for i in row[3:10]))
                self.assertTrue(all(12000<=i<16800 for i in row[10:14]))
                self.assertTrue(all(20400<=i<25520 for i in row[14:]))

    def test_seed(self):
        self.assertNotEqual(d.schedule('a'),d.schedule('b'))
        self.assertEqual(d.schedule('a'),d.schedule('a'))
