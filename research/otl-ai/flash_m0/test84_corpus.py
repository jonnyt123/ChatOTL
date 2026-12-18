import unittest
import corpus84 as d


class Isolation(unittest.TestCase):
    def setUp(self):
        self.row = dict(source='snli',group='photo1',split='test',index=1,id='id',
                        a='The man is sitting.',b='A person sits.',label=0)

    def test_image(self):
        self.assertFalse(d.evaluation([self.row],set(),{('snli','photo1')}))

    def test_sentence(self):
        self.assertFalse(d.evaluation([self.row],{d.c.sentkey('  a PERSON sits. ')},set()))

    def test_swap(self):
        r = self.row
        self.assertEqual(d.evaluation([r,dict(r,a=r['b'],b=r['a'])],set(),set()),[r])

    def test_unknown(self):
        self.assertFalse(d.eligible(dict(self.row,label=-1)))

    def test_width(self):
        self.assertFalse(d.eligible(dict(self.row,b='abc '*33)))

    def test_train_block(self):
        with self.assertRaises(ValueError):
            d.evaluation([dict(self.row,split='train')],set(),set())

    def test_overlap_boundary(self):
        self.assertTrue(d.overlap(dict(a='one two three four',b='one two three four five')))
        self.assertFalse(d.overlap(dict(a='one two three',b='one two three four five')))

    def test_synthetic(self):
        self.assertEqual(d.c.digest(d.c.canonical(d.panel83.fit())),d.SYNTHETIC)
