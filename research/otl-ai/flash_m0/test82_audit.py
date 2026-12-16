import unittest
import audit82 as a


class Audit(unittest.TestCase):
    def test_all_labels(self):
        for rows in [a.p.fit()[0],*a.p.panels().values()]:
            a.validate(rows)

    def test_forged_label(self):
        r = a.p.fresh()[0]
        with self.assertRaisesRegex(ValueError,'rendered label'):
            a.validate([dict(r,label=1)])

    def test_conflicting_fact(self):
        r = a.p.fresh()[0]
        with self.assertRaisesRegex(ValueError,'duplicate fact'):
            a.validate([dict(r,a=r['b']+' '+r['b'])])

    def test_order(self):
        rows = a.p.fresh()
        stats = a.audit81.stats(rows,[r['label'] for r in rows])
        self.assertEqual((stats['perfect'],stats['groups'],stats['flips']),(384,384,0))
