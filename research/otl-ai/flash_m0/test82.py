import json
import unittest
import panel82 as p
import role82


class Events(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.annotations = p.fit()
        cls.tests = p.panels()
        cls.encoder = role82.Encoder(role82.fit(cls.annotations))

    def test_limits(self):
        p.check(self.rows,self.tests)
        self.assertEqual(sum(map(len,self.tests.values())),20480)

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            p.check(self.rows[:-1]+self.rows[:1],self.tests)

    def test_overlap(self):
        with self.assertRaises(ValueError):
            p.check(self.rows,dict(self.tests,invalid=self.rows[:1]))

    def test_round_trip(self):
        restored = role82.Encoder(json.loads(json.dumps(self.encoder.state)))
        for s in self.annotations:
            self.assertEqual(restored.tag(s),self.encoder.tag(s))

    def test_training_tags(self):
        for s,tags in self.annotations.items():
            target = tuple(' '.join(t for t,y in zip(role82.words(s),tags) if y==k)
                           for k in range(1,5))
            self.assertEqual(self.encoder.tag(s),target)

    def test_symmetry(self):
        for r in self.rows[:20]:
            x = self.encoder.features(r['a'],r['b'])
            y = self.encoder.features(r['b'],r['a'])
            self.assertEqual(x[:5],y[:5])
