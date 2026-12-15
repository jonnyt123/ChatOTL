import unittest
import corpus71 as c


class BindingCorpus(unittest.TestCase):
    def test_spans(self):
        z=c.clause('An eager child thanked a painter yesterday.',[0,0,1,3,0,2,0])
        self.assertEqual(z['foil'],'a painter thanked an eager child')
        self.assertTrue(z['trimmed'])
        self.assertEqual(sorted(z['b'].split()),sorted(z['foil'].split()))

    def test_ignore_ambiguous(self):
        for s in ('A cat is a pet','A cat chased a cat','A cat chased two dogs'):
            self.assertIsNone(c.clause(s,[0,1,3,0,2]))
        self.assertIsNone(c.clause('A pilot helped a mechanic',None))

    def test_forbidden(self):
        for s in ('hans','paws'):
            with self.assertRaises(ValueError):
                list(c.candidates(dict(source=s,split='train'),'train'))

    def test_derived_quarantine(self):
        b=c.parent.Block()
        z=dict(c.clause('A driver thanked a nurse',[0,1,3,0,2]),source='snli',split='train',group='id')
        self.assertEqual(c.select([z,z],'train',b,10),[z])
        b.add_text('A nurse thanked a driver!')
        b.tokens.clear()
        b.sent.clear()
        self.assertFalse(c.select([z],'train',b,10))

    def test_accounting(self):
        self.assertEqual(c.budget()['positions'],49152000)
        self.assertLess(2*len(c.SLOTS)/8/c.STEPS,.05)
