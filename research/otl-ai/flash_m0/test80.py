import unittest
from panel80 import build, digest, metrics, validate


class MatchedControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = build()

    def test_identity(self):
        self.assertEqual(digest(self.rows),'4efdc5002eee14d77cc762aaf385a8557bb5055cb6a9cd9882281c71e86b68d1')

    def test_voice(self):
        for i in range(0,len(self.rows),16):
            a,b = self.rows[i:i+8],self.rows[i+8:i+16]
            self.assertEqual([x['label'] for x in a],[x['label'] for x in b])

    def test_reverse_unknown(self):
        for i in range(0,len(self.rows),4):
            a,b,c,d = self.rows[i:i+4]
            self.assertEqual({a['label'],b['label']},{0,2})
            self.assertEqual([c['label'],d['label']],[1,1])

    def test_perfect(self):
        r = metrics(self.rows,[x['label'] for x in self.rows])
        self.assertEqual((r['complete_groups'],r['order_flips']),(1024,0))

    def test_constant(self):
        r = metrics(self.rows,[1]*8192)
        self.assertEqual((r['correct'],r['balanced_accuracy'],r['complete_groups']),(4096,1/3,0))

    def test_missing(self):
        with self.assertRaises(ValueError):
            metrics(self.rows,[0]*8191)

    def test_tamper(self):
        with self.assertRaises(ValueError):
            validate([dict(self.rows[0],label=1)]+self.rows[1:])
