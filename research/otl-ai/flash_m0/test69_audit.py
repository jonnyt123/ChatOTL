import unittest
import verify69 as v


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(source='mnli',genre='travel',a='a person',b='a person',index=2,label=2)]
        self.panel=dict(predictions=[[2,2,0]],count=1,exact=0,groups={'travel/high/2':[1,0]},
                        confusion=[[0,0,0],[0,0,0],[1,0,0]])
        v.reconcile('mnli/validation_matched',self.rows,self.panel)

    def test_wrong_genre(self):
        self.rows[0]['genre']='government'
        self.assertRaises(ValueError,v.reconcile,'mnli/validation_matched',self.rows,self.panel)

    def test_wrong_row(self):
        self.panel['predictions'][0][0]+=1
        self.assertRaises(ValueError,v.reconcile,'mnli/validation_matched',self.rows,self.panel)

    def test_matrix(self):
        self.panel['confusion'][2]=[0,1,0]
        self.assertRaises(ValueError,v.reconcile,'mnli/validation_matched',self.rows,self.panel)

    def test_replay(self):
        self.assertRaises(ValueError,v.exposures,[[]]*2999+[[1]],[])

    def test_paired(self):
        preds={arm:{k:[[2,2,int(arm.startswith('context'))*2]] for k in v.l.PANEL} for arm in v.p.ARMS}
        result=v.contrasts(preds)
        self.assertEqual(result['lexical_margin to context_margin']['snli/test']['gains'],1)
        self.assertEqual(result['context_ce to context_margin']['snli/test']['net'],0)

    def test_diagnostics(self):
        rows=[dict(a='The pilot helped the doctor.', b='The doctor helped the pilot.')]
        d=v.diagnostics(rows,[[7,1,0]])
        self.assertEqual(d['swapped_definite_arguments/1'],[1,0])
        self.assertEqual(d['crossing/1'],[1,0])
        rows[0]['b']='The pilot did not help the doctor.'
        d=v.diagnostics(rows,[[7,1,1]])
        self.assertEqual(d['negation_asymmetry/1'],[1,1])
        self.assertNotIn('swapped_definite_arguments/1',d)
