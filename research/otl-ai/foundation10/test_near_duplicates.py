import random
import unittest
from itertools import combinations
from near_duplicates import audit, shingles


class NearDuplicateTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(shingles('HELLO, world! It’s a lovely day.'), shingles("hello world it's a lovely day"))

    def test_exact_duplicate(self):
        self.assertEqual(len(audit([('a', {1, 2}), ('b', {1, 2})])['pairs']), 1)

    def test_boundary(self):
        self.assertEqual(len(audit([('a', set(range(4))), ('b', set(range(5)))])['pairs']), 1)

    def test_below_threshold(self):
        self.assertEqual(audit([('a', set(range(3))), ('b', set(range(5)))])['pairs'], [])

    def test_empty(self):
        self.assertEqual(audit([('a', set())])['empty_shingle_documents'], ['a'])

    def test_duplicate_ids(self):
        with self.assertRaises(ValueError):
            audit([('a', {1}), ('a', {2})])

    def test_random_brute_force_equivalence(self):
        rng = random.Random(20261211)
        for _ in range(100):
            docs = [(str(i), set(rng.sample(range(25), rng.randrange(1, 26)))) for i in range(30)]
            for num, den in ((1, 2), (4, 5), (1, 1)):
                expected = {frozenset((a, b)) for (a, x), (b, y) in combinations(docs, 2)
                            if len(x & y) * den >= len(x | y) * num}
                actual = {frozenset((p['a'], p['b'])) for p in audit(docs, num, den)['pairs']}
                self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
