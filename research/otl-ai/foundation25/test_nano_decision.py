import copy
import unittest
from nano_decision import assess

def anchor():
    # Measured F44 scores; compact synthetic corpus fields for unit tests only.
    return {'selected_step':468640,'recovery_bit_exact':True,'config':{'layers':8},'corpus':{'documents':2715514,'tokens_1028':1396737385,'tokens_772':1477573898,'excluded_ids':1980,'historical_admission':0},'baseline':{'unseen256':{'perplexity':2.9705094163}},'final_fp32':{'selection256':{'bits_per_utf8_byte':1.0437192331,'documents':256,'targets':129949},'unseen256':{'perplexity':2.9654800573,'documents':256,'targets':125458}},'final_fresh':{'perplexity':2.9562949375,'documents':512,'targets':239999}}

def child(parent,ppl,eligible=True):
    r=copy.deepcopy(parent);r['parent_step']=parent['selected_step'];r['selected_step']+=24000;r['actual_updates']=24000;r['baseline']=copy.deepcopy(parent['final_fp32']);r['baseline_fresh']=copy.deepcopy(parent['final_fresh']);r['final_fp32']['unseen256']['perplexity']=ppl;r['final_fp32']['selection256']['bits_per_utf8_byte']-=.001;r['final_fresh']['perplexity']+=(-.001 if eligible else .1);return r

class DecisionTests(unittest.TestCase):
    def test_pending(self):
        self.assertEqual(assess(anchor(),[])['next_action'],'recover_foundation47')
    def test_plateau(self):
        a=anchor(); self.assertEqual(assess(a,[child(a,2.963)])['stop_reason'],'plateau')
    def test_target(self):
        a=anchor();self.assertEqual(assess(a,[child(a,2.949)])['stop_reason'],'target')
    def test_budget(self):
        a=anchor();b=child(a,2.956);c=child(b,2.955);d=child(c,2.954,False);r=assess(a,[b,c,d]);self.assertEqual(r['stop_reason'],'budget');self.assertEqual(r['selected_step'],c['selected_step']);self.assertFalse(r['release_qualified'])
    def test_reject_regression(self):
        a=anchor();self.assertEqual(assess(a,[child(a,2.94,False)])['selected_step'],468640)
    def test_wrong_parent(self):
        a=anchor();b=child(a,2.95);b['parent_step']=1
        with self.assertRaises(ValueError):assess(a,[b])
    def test_after_stop(self):
        a=anchor();b=child(a,2.949);c=child(b,2.94)
        with self.assertRaises(ValueError):assess(a,[b,c])
    def test_mismatched_panel(self):
        a=anchor();b=child(a,2.95);b['final_fresh']['targets']+=1
        with self.assertRaises(ValueError):assess(a,[b])
    def test_corpus(self):
        a=anchor();b=child(a,2.95);b['corpus']['historical_admission']=1
        with self.assertRaises(ValueError):assess(a,[b])
    def test_nonfinite(self):
        a=anchor();b=child(a,float('nan'))
        with self.assertRaises(ValueError):assess(a,[b])
    def test_recovery(self):
        a=anchor();b=child(a,2.95);b['recovery_bit_exact']=False
        with self.assertRaises(ValueError):assess(a,[b])
    def test_cap(self):
        a=anchor();b=child(a,2.95)
        with self.assertRaises(ValueError):assess(a,[b]*4)
if __name__=='__main__':unittest.main()
