from unittest import TestCase
from compare87 import flips


class Flips(TestCase):
    def test_recovered_and_lost(self):
        x = flips('0012','1111','1002','0110')
        for row in x.values():
            self.assertEqual(row,dict(recovered=1,lost=1))

    def test_ignore_swaps_and_off_panel(self):
        x = flips('012','011','001','112')
        self.assertEqual(x['entailment']['lost'],0)
        self.assertEqual(x['non_entailment'],dict(recovered=1,lost=0))

    def test_short_predictions(self):
        with self.assertRaises(ValueError):
            flips('01','11','01','1')


class Scoring(TestCase):
    def test_overlap(self):
        from score87 import overlap
        self.assertTrue(overlap(dict(a='The bird sings',b='The bird sings')))
        self.assertFalse(overlap(dict(a='The bird sings',b='Children dance')))
