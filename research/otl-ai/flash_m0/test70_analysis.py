import unittest
import analyze70 as a


class Summary(unittest.TestCase):
    def test_confusions(self):
        panels={k:dict(confusion=[[n,0,0],[0,n-1,1],[0,2,n-2]],exact=3*n-3) for k,n in zip(a.NLI,(200,150,150))}
        panels['hans/test']=dict(confusion=[[280,20],[130,170]],exact=450,diagnostics={'swapped_definite_arguments/1':[14,10]})
        panels[a.FRESH[0]]=panels['snli/test']
        r=a.breakdown(panels)
        self.assertEqual(r['neutral_to_contradiction'],3)
        self.assertEqual(r['contradiction_to_neutral'],6)
        self.assertEqual(r['nli_correct'],1491)
        self.assertEqual(r['hans_nonentailment'],170)
        panels['snli/test']['confusion'][1][0]+=1
        self.assertRaises(ValueError,a.breakdown,panels)
