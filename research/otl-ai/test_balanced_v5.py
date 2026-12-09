import collections
import random
import unittest
from balanced_v5 import balanced_batch, curriculum

class BalancedTests(unittest.TestCase):
    def test_determinism_and_no_eval_prompts(self):
        rows, heldout, old, fresh = curriculum()
        groups = collections.defaultdict(list)
        for row in rows:
            groups[row['task']].append(row)
        batch = balanced_batch(rows, groups, random.Random(72))
        self.assertEqual(batch, balanced_batch(rows, groups, random.Random(72)))
        self.assertEqual(len(batch), 32)
        self.assertFalse({row['prompt'] for row in batch} & {row['prompt'] for row in heldout + old + fresh})

    def test_minority_sampling(self):
        rows = [{'task':'a','prompt':str(i)} for i in range(1000)] + [{'task':'b','prompt':'rare'}]
        groups = {k:[r for r in rows if r['task']==k] for k in ['a','b']}
        rng = random.Random(9)
        counts = collections.Counter(r['task'] for _ in range(100) for r in balanced_batch(rows, groups, rng))
        self.assertGreater(counts['b'], 500)
        self.assertLess(counts['b'], 1100)

if __name__ == '__main__':
    unittest.main()
