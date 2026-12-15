"""Audit-only reconciliation tests; no optimizer updates or downloads."""
import copy,unittest
import verify68 as v
class Audit68(unittest.TestCase):
    def setUp(self):
        self.rows={'snli/test':[dict(index=10,label=0),dict(index=20,label=2)],
                   'hans/test':[dict(index=2,label=1,a='A dog chased a cat.',b='A cat chased a dog.')],
                   'mnli/train':[]}
        self.result=dict(language={'snli/test':dict(count=2,exact=1,confusion=[[1,0,0],[0,0,0],[0,1,0]],predictions=[dict(index=10,label=0,prediction=0),dict(index=20,label=2,prediction=1)])},
                         additional={'hans/test':dict(count=1,exact=0,confusion=[[0,0],[1,0]],predictions=[dict(index=2,label=1,prediction=0)],groups={'hans/high/1':dict(count=1,exact=0)})})
    def test_exact_reconciliation(self):
        a=v.reconcile_predictions(self.rows,self.result)
        self.assertEqual(a['snli/test']['exact'],1)
        self.assertEqual(a['hans/test']['count'],1)
    def test_missing_panel(self):
        self.result['additional'].clear()
        with self.assertRaises(ValueError):v.reconcile_predictions(self.rows,self.result)
    def test_identity_and_bounds(self):
        for key,value in [('index',11),('label',1),('prediction',3),('prediction',True)]:
            r=copy.deepcopy(self.result);r['language']['snli/test']['predictions'][0][key]=value
            with self.assertRaises(ValueError):v.reconcile_predictions(self.rows,r)
    def test_wrong_confusion(self):
        self.result['language']['snli/test']['confusion'][0][0]=2
        with self.assertRaises(ValueError):v.reconcile_predictions(self.rows,self.result)
    def test_wrong_group(self):
        self.result['additional']['hans/test']['groups']['hans/high/1']['exact']=1
        with self.assertRaises(ValueError):v.reconcile_predictions(self.rows,self.result)
    def test_duplicate_source_index(self):
        self.rows['snli/test'][1]['index']=10
        self.result['language']['snli/test']['predictions'][1]['index']=10
        with self.assertRaises(ValueError):v.reconcile_predictions(self.rows,self.result)
if __name__=='__main__':unittest.main()
