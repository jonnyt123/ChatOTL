import unittest
from audit79_anchor import reconcile


class HistoricalEvidence(unittest.TestCase):
    def setUp(self):
        common = dict(inputs='i', initial='w', rng_before='r', rng_after='s',
                      loss='l', gradients={'w': 'g'})
        scope = dict(trace='t', profile='portable')
        self.old = dict(**scope, cases={'k': dict(**common, hypothetical_adamw=['a'])})
        case = dict(**common, candidates={'expression_fp64': ['a'], 'expression_fp32': ['b']})
        self.data = dict(**scope, cases={'k': case}, reference_matches={'k': True})

    def test_precision(self):
        self.assertEqual(reconcile(self.data, self.old), 1)
        self.data['profile'] = self.old['profile'] = 'controlled'
        with self.assertRaisesRegex(ValueError, 'flags'):
            reconcile(self.data, self.old)

    def test_forged_match(self):
        for field in ('loss', 'gradients', 'initial', 'inputs', 'rng_before', 'rng_after'):
            with self.subTest(field=field):
                case = self.data['cases']['k']
                original = case[field]
                case[field] = 'changed'
                with self.assertRaisesRegex(ValueError, 'flags'):
                    reconcile(self.data, self.old)
                case[field] = original

    def test_missing_reference(self):
        self.old['cases'].clear()
        with self.assertRaisesRegex(ValueError, 'flags'):
            reconcile(self.data, self.old)

    def test_trace(self):
        self.old['trace'] = 'other'
        with self.assertRaisesRegex(ValueError, 'scope'):
            reconcile(self.data, self.old)


class RepairInvariants(unittest.TestCase):
    def setUp(self):
        from copy import deepcopy
        mode = 'expression_fp64'
        stage = dict(first_moment='m', second_moment='v', decayed_weight='d', sqrt='s')
        entry = dict(initial='w', inputs='x', rng_before='a', rng_after='b', gradients='g',
                     loss='l', candidates={mode: ['m','v','w']}, stages={mode: {'t': stage}})
        self.old = dict(trace='trace', cases={'k': entry})
        self.new = deepcopy(self.old)
        self.entry = self.new['cases']['k']
        self.stage = self.entry['stages'][mode]['t']

    def test_root_can_change(self):
        from verify79_repair import unchanged
        self.stage['sqrt'] = 'new'
        unchanged(self.old, self.new)

    def test_moment_drift(self):
        from verify79_repair import unchanged
        self.stage['second_moment'] = 'new'
        with self.assertRaisesRegex(ValueError, 'second_moment'):
            unchanged(self.old, self.new)

    def test_candidate_drift(self):
        from verify79_repair import unchanged
        self.entry['candidates']['expression_fp64'][2] = 'new'
        with self.assertRaisesRegex(ValueError, 'stored candidate'):
            unchanged(self.old, self.new)
