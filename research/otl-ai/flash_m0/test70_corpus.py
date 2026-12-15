import random
import unittest
import corpus70 as d


class Corpus(unittest.TestCase):
    def row(self,**kwargs):
        return dict(dict(a='The child thanked a teacher at school.',b='A teacher thanked the child.',
                         source='mnli',genre='travel',split='train',index=0,label=1,group='g'),**kwargs)

    def test_syntax(self):
        tree='(ROOT (S (NP (DT The) (NN child)) (VP (VBD thanked) (NP (DT the) (NN teacher))) (. .)))'
        self.assertEqual(d.roles(tree,'The child thanked the teacher.'),[0,1,3,0,2])
        self.assertIsNone(d.roles(tree,'The teacher thanked the child.'))

    def test_quarantine(self):
        b=d.Block()
        b.add([self.row()])
        self.assertTrue(b.excludes(self.row(group='new',a='The child thanked a librarian at school',b='Elsewhere.')))
        self.assertTrue(b.excludes(self.row(group='new',a='A teacher thanked the child!',b='Other text.')))
        self.assertTrue(b.excludes(self.row(a='Changed',b='Changed')))

    def test_excluded_genres_and_heldouts(self):
        for genre in ('fiction','telephone','face-to-face','letters'):
            self.assertFalse(d.allowed(self.row(genre=genre),'mnli','train'))
        self.assertRaises(ValueError,d.allowed,self.row(source='hans'),'hans','train')
        self.assertRaises(ValueError,d.allowed,self.row(split='test'),'mnli','train')

    def test_repetition_cap(self):
        self.assertRaises(ValueError,d.cycle,[1,2],9,random.Random(1))
        self.assertEqual(sorted(d.cycle([1,2],8,random.Random(1))),[1]*4+[2]*4)

    def test_source_order(self):
        self.assertTrue(d.crossing(self.row()))
        self.assertFalse(d.crossing(self.row(b='The child thanked someone.')))

    def test_budget(self):
        self.assertEqual(d.budget()['positions'],49152000)
        self.assertEqual(d.budget()['primary'],23920)
        self.assertEqual(d.budget()['replay'],80)
