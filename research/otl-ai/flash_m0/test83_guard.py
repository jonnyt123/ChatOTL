import unittest
import audit83
import challenge83
import guard83
import panel83


class GuardTests(unittest.TestCase):
    def test_irregular(self):
        for x,y in [('sitting','sat'),('drying','dried'),('bleeding','bled')]:
            self.assertTrue(guard83.ambiguous(x,y))
            self.assertTrue(guard83.ambiguous(y,x))

    def test_distinct(self):
        self.assertFalse(guard83.ambiguous('clapping','climbing'))
        self.assertFalse(guard83.ambiguous('knocking','knotted'))

    def test_challenge(self):
        rows = challenge83.build()
        audit83.validate(rows,challenge83.PEOPLE,challenge83.VERBS)
        self.assertEqual(len({(r['a'],r['b']) for r in rows}),2304)
        vocab = set(' '.join(challenge83.PEOPLE+challenge83.VERBS).split())
        self.assertFalse(vocab & set(' '.join(panel83.TRAIN+panel83.NEW+
            panel83.TRAIN_PEOPLE+panel83.TEST_PEOPLE).split()))

    def test_invalid_label(self):
        r = challenge83.build()[0]
        with self.assertRaises(ValueError):
            audit83.validate([dict(r,label=1)],challenge83.PEOPLE,challenge83.VERBS)
