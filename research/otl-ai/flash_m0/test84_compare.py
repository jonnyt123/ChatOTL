import unittest
import compare84 as c


class Paired(unittest.TestCase):
    def test_equal_totals(self):
        self.assertEqual(c.paired('012','002','011','111'),dict(fixed=1,lost=1,delta=0))

    def test_subset(self):
        self.assertEqual(c.paired('012','002','011','010'),dict(fixed=1,lost=0,delta=1))

    def test_omission(self):
        with self.assertRaises(ValueError):
            c.stats('012','01','111')

    def test_empty(self):
        with self.assertRaises(ValueError):
            c.stats('012','012','000')

    def test_classes(self):
        self.assertEqual(c.stats('012','021','111')['confusion'],[[1,0,0],[0,0,1],[0,1,0]])
