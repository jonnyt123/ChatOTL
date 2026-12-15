import unittest
from analyze73 import digest,fresh_check,replicated,triplet_check,FRESH

class Foundation73Closure(unittest.TestCase):
    def fixture(self):
        rows=[]
        for g in range(32):
            for y in range(3):
                rows.append(dict(source='snli',split='validation',group=str(g),label=y,index=3*g+y,
                                 sentence_sha256=[digest(['a',g]),digest(['b',g,y])]))
        return dict(source='snli/validation',count=len(rows),identities=rows,digest=digest(rows))
    def test_fresh_count(self):
        self.assertEqual(fresh_check(self.fixture()),96)
    def test_fresh_duplicate_group(self):
        f=self.fixture()
        for z in f['identities'][3:6]: z['group']='0'
        f['digest']=digest(f['identities'])
        with self.assertRaises(ValueError): fresh_check(f)
    def test_fresh_digest_and_labels(self):
        f=self.fixture()
        f['identities'][0]['label']=1
        with self.assertRaises(ValueError): fresh_check(f)
        f['digest']=digest(f['identities'])
        with self.assertRaises(ValueError): fresh_check(f)
    def test_triplet_impossible(self):
        t=dict(count=32,complete=5,three_distinct_predictions=6,both_neutral_and_contradiction=7)
        triplet_check(t,32,20)
        with self.assertRaises(ValueError): triplet_check(t,32,10)
    def test_replication_not_average(self):
        def m(x): return dict(scores={FRESH:x},nli_correct=x,fresh_triplets={'complete':x},triplets={'complete':x},hans_nonentailment=x,role={'both_binary_correct':x})
        z=replicated(dict(context_control_a=m(10),context_control_b=m(10),context_contrast_a=m(15),context_contrast_b=m(9)))
        self.assertEqual(z[FRESH]['mean'],2)
        self.assertFalse(z[FRESH]['improves_both'])
        self.assertFalse(z[FRESH]['nonregresses_both'])
