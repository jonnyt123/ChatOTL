import random,unittest
from full_gate53 import Join,similar,grams,audit,flags,prefix_len
from count53 import count
def row(i,split,p,a,g=None):
    return {'id':str(i),'source':'test','group':g or str(i),'split':split,'prompt':p,'answer':a}
class FullTests(unittest.TestCase):
    def test_prefix_oracle(self):
        rng=random.Random(53);j=Join();sets=[]
        for _ in range(500):
            fs=set(rng.sample(range(40),rng.randrange(1,25)))
            self.assertEqual(set(j.query(fs)),{i for i,s in enumerate(sets) if similar(fs,s)})
            j.add(fs);sets.append(fs)
    def test_near_boundary(self):
        j=Join();j.add(set(range(10)))
        self.assertEqual(list(j.query(set(range(8)))),[0])
        self.assertEqual(list(j.query(set(range(7)))),[])
    def test_cross_group(self):
        r=[row(1,'train','Shared request','first','A'),row(2,'train','different','second','A'),row(3,'validation','shared request','third','B'),row(4,'validation','unique question','unique answer','C')]
        s,a=audit(r,[]);self.assertEqual([x['id'] for x in s],['4']);self.assertEqual(a['cross_split_pairs'],1)
    def test_blocked_passage(self):
        p=' '.join('word'+str(i) for i in range(32))
        r=[row(1,'train',p,'answer')]
        s,a=audit(r,['unrelated '+p+' tail']);self.assertEqual(s,[]);self.assertEqual(a['blocked_matches'],1)
    def test_within_duplicate(self):
        r=[row(1,'train','Same prompt','Same answer'),row(2,'train','same PROMPT','same answer')]
        s,a=audit(r,[]);self.assertEqual([x['id'] for x in s],['1']);self.assertEqual(a['within_split_exact_duplicate_records'],1)
    def test_privacy_group(self):
        r=[row(1,'train','Contact test@example.com','reply','A'),row(2,'train','other','answer','A'),row(3,'validation','garden','flower')]
        s,a=audit(r,[]);self.assertEqual([x['id'] for x in s],['3']);self.assertEqual(a['lexical_flag_counts']['email'],1)
    def test_token_counts(self):
        self.assertEqual(count('éab',{b'ab'}),3)
        self.assertEqual(count('ababa',{b'ab'}),3)
        self.assertEqual(count('你好',set()),6)
    def test_no_admission(self):
        s,a=audit([row(1,'train','unique question','unique answer')],[])
        self.assertEqual(a['training_admission'],0);self.assertFalse(a['privacy_content_review_complete'])
if __name__=='__main__':unittest.main()
