import unittest
import verify71 as v


class Audit(unittest.TestCase):
    def test_ignores_small_differences(self):
        data=[dict(verb='opened',trimmed=False),dict(verb='closed',trimmed=True)]
        z=v.ranking([.2,.200001,.9,-.1],data,{'opened'})
        self.assertEqual(z['all']['tied'],1)
        self.assertEqual(z['verb_unseen']['preferred'],1)
        self.assertEqual(z['all']['both_binary_correct'],1)

    def test_missing_scores(self):
        self.assertRaises(ValueError,v.ranking,[1.],[],set())

    def test_triplets(self):
        self.assertRaises(ValueError,v.triplet_scores,[[2,0,0],[3,1,1]])
        r=v.triplet_scores([[1,0,1],[2,1,1],[3,2,2]])
        self.assertEqual(r['complete'],0)
        self.assertEqual(r['both_neutral_and_contradiction'],1)

    def test_wrong_order(self):
        self.assertRaises(ValueError,v.triplet_scores,[[2,0,0],[3,2,2],[4,1,1]])

    def test_replay(self):
        self.assertRaises(ValueError,v.exposures,[[]]*5999+[[0]],[],{},'pair')

    def test_bad_binding(self):
        z=dict(source='snli',split='train',index=5,a='A painter thanked a nurse',roles=[[0,1,3,0,2],None])
        e=dict(z,side='a',verb='thanked',b='a painter thanked a nurse',foil='a nurse thanked a painter',trimmed=False)
        local=dict(training={'snli':[z]})
        v.check_sources(local,[e],[])
        self.assertRaises(ValueError,v.check_sources,local,[e],[e])
        self.assertRaises(ValueError,v.check_sources,local,[dict(e,foil=e['b'])],[])

    def test_parity(self):
        report=dict(agreement=32,max_delta=0.,nll=1.,predictions=[[1,0,1]])
        self.assertRaises(ValueError,v.check_outputs,report,report['predictions'],1.,.000021)
