import unittest
from unittest.mock import patch
from select96 import choose,KEYS
from audit96 import gates96,identity_check

class F96Audit(unittest.TestCase):
    def test_validation_only(self):
        def panel():
            return dict(labels='012012',high='000000',seeds={s:dict(scores={
                'parent':dict(pred='002012'),'control':dict(pred='012012'),'neutral':dict(pred='012011')}) for s in 'ab'})
        records={k:panel() for k in KEYS}
        z=choose(records)
        self.assertEqual(z['selected'],'control')
        self.assertTrue(z['comparisons']['neutral']['failures'])
        with self.assertRaises(ValueError):choose(dict(records,test=panel()))
        for p in records.values():
            for s in 'ab':p['seeds'][s]['scores']['control']['pred']='002012'
        self.assertEqual(choose(records)['selected'],'parent')

    def test_history_gates(self):
        a=dict(correct=12,hard=4,false=1,missed=2,complete=2,
               confusion=[[4,0,0],[0,4,0],[0,0,4]])
        rec=dict(f93={k:dict(parent=a,calibrated=a) for k in ('f96','mnli_validation','mnli_test')})
        with patch('audit96.gates95',side_effect=lambda rec:['old_failure']):
            self.assertEqual(gates96(rec),['old_failure','f96_no_gain'])
            rec['f93']['mnli_test']['calibrated']=dict(a,confusion=[[4,0,0],[0,3,1],[0,0,4]])
            self.assertIn('mnli_test_class1',gates96(rec))
