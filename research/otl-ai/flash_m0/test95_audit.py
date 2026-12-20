import unittest
from audit95 import cross_exclusion,nc_counts,gates95
from unittest.mock import patch

class F95Audit(unittest.TestCase):
    def test_nc(self):
        self.assertEqual(nc_counts([0,1,1,2,2],[1,2,1,1,2]),
            dict(neutral_to_contradiction=1,contradiction_to_neutral=1,neutral_correct=1,contradiction_correct=1))

    def test_disjoint(self):
        a=[dict(index=1,group='a',sentence_sha256=['x','y'])]
        b=dict(index=2,group='b',sentence_sha256=['u','v'])
        cross_exclusion(a,[b])
        for change in [dict(index=1),dict(group='a'),dict(sentence_sha256=['x','v'])]:
            with self.assertRaises(Exception):cross_exclusion(a,[dict(b,**change)])

    def test_no_relaxation(self):
        baseline=dict(correct=20,complete=5,hard=10,false=4,missed=5)
        with patch('audit95.gates94',side_effect=lambda rec:['old_failure']):
            self.assertEqual(gates95(dict(f93={'f95':dict(parent=baseline,calibrated=baseline)})),
                             ['old_failure','f95_no_gain'])
            better=dict(baseline,correct=21)
            self.assertEqual(gates95(dict(f93={'f95':dict(parent=baseline,calibrated=better)})),['old_failure'])
