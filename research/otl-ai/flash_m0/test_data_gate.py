import unittest,tempfile,json,pathlib,copy
from data_gate import *
def row(i,split,prompt,answer,group=None):
    return {'id':str(i),'source':'fixture','group':group or str(i),'split':split,'prompt':prompt,'answer':answer}
class GateTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(norm('Ｃafé!   TEST'),norm('café test'))
    def test_cross_exact(self):
        r=[row(1,'train','Hello WORLD!','First reply'),row(2,'validation','hello world','Second reply')]
        self.assertEqual(audit_splits(r)['cross_split_pairs'],1)
    def test_cross_near(self):
        p='one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen'
        self.assertEqual(audit_splits([row(1,'train',p,'first'),row(2,'validation',p+' sixteen','second')])['cross_split_pairs'],1)
    def test_group_guard(self):
        with self.assertRaises(ValueError):audit_splits([row(1,'train','a','b','same'),row(2,'validation','c','d','same')])
    def test_duplicate_id(self):
        with self.assertRaises(ValueError):audit_splits([row(1,'train','a','b'),row(1,'train','c','d')])
    def test_blocked_exact(self):
        self.assertEqual(audit_splits([row(1,'train','Text A','Text B')],['TEXT A!'])['blocked_ids'],['1'])
    def test_blocked_passage(self):
        p=' '.join('word'+str(i) for i in range(32))
        self.assertEqual(audit_splits([row(1,'train',p,'answer')],['unrelated prefix '+p+' '+ ' '.join('other'+str(i) for i in range(100))])['blocked_ids'],['1'])
    def test_clean_no_approval(self):
        r=audit_splits([row(1,'train','garden','flower'),row(2,'validation','rocket','planet')])
        self.assertEqual(r['cross_split_pairs'],0);self.assertEqual(r['training_admission'],0)
        with self.assertRaises(PermissionError):authorize_training(r)
    def test_empty(self):
        with self.assertRaises(ValueError):audit_splits([row(1,'train','!!!','answer')])
    def test_cross_passage(self):
        p=' '.join('word'+str(i) for i in range(32))
        a=' '.join('alpha'+str(i) for i in range(100))
        b=' '.join('beta'+str(i) for i in range(100))
        self.assertEqual(audit_splits([row(1,'train',a+' '+p,'first'),row(2,'validation',p+' '+b,'second')])['cross_split_pairs'],1)
    def test_group_quarantine(self):
        r=[row(1,'train','Shared question','First answer','treeA'),row(2,'train','other prompt','other answer','treeA'),row(3,'validation','shared question','third answer','treeB'),row(4,'validation','unique','unique answer','treeC')]
        survivors,report=quarantine_groups(r)
        self.assertEqual([x['id'] for x in survivors],['4'])
        self.assertEqual(report['quarantined_group_count'],2)
        self.assertEqual(report['excluded_records'],3)
        self.assertEqual(report['final']['cross_split_pairs'],0)
        self.assertEqual(report['admitted'],0)
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d);rev='a'*40
            (p/'LICENSE').write_text('Apache License\nVersion 2.0')
            (p/'metadata.json').write_text(json.dumps({'id':'OpenAssistant/oasst1','sha':rev,'cardData':{'license':'apache-2.0'}}))
            for n in ('README.md','train.parquet','validation.parquet'):(p/n).write_text('fixture')
            m={'schema':'flash-candidate-v1','source':'OpenAssistant/oasst1','revision':rev,'license':'Apache-2.0','status':'quarantine','training_admission':0,'final_evaluation_admission':0,'files':{f.name:{'bytes':f.stat().st_size,'sha256':sha(f)} for f in p.iterdir()}}
            self.assertTrue(validate_manifest(p,m))
            for key,value in [('revision','main'),('license','unknown'),('training_admission',1),('status','approved')]:
                n=copy.deepcopy(m);n[key]=value
                with self.assertRaises(ValueError):validate_manifest(p,n)
            (p/'train.parquet').write_text('tamper')
            with self.assertRaises(ValueError):validate_manifest(p,m)
if __name__=='__main__':unittest.main()
