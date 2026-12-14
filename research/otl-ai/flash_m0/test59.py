import json,pathlib,tempfile,unittest,time,hashlib,base64
from learn59 import fixtures,answer,init,advance,STEPS
from learn58 import fixtures58
from run59 import Ledger,LIMIT_POSITIONS,REPLAY
from review59 import verify_export,authorize_real_training
from review55 import openssl,key_der
from review53 import canonical
from ledger54 import filehash
import test58
class LearningTests(unittest.TestCase):
    def test_groups(self):
        rows=fixtures();groups={}
        for r in rows:
            self.assertEqual(groups.setdefault(r['group'],r['split']),r['split'])
        self.assertEqual(len({r['prompt'] for r in rows}),len(rows))
    def test_novel_symbols(self):
        rows=fixtures();train=set(''.join(r['symbols'] for r in rows if r['split']=='train'))
        novel=set(''.join(r['symbols'] for r in rows if r['split']=='new_symbols'))
        self.assertFalse(train&novel)
    def test_archive_disjoint(self):
        self.assertFalse({r['prompt'] for r in fixtures() if r['split']=='train'}&{r['prompt'] for r in fixtures58()})
    def test_operations(self):
        self.assertEqual(answer('swap+first','ABCD'),'D');self.assertEqual(answer('swap+swap','ABCD'),'ABCD');self.assertEqual(answer('unknown','ABCD'),'?')
    def test_length_and_style(self):
        rows=fixtures();self.assertTrue(all(len(r['symbols'])>=5 for r in rows if r['split']=='longer'))
        self.assertTrue(all(r['prompt'].startswith('input ') for r in rows if r['split']=='new_wording'))
        self.assertFalse(any(r['prompt'].startswith('input ') for r in rows if r['split']=='train'))
class LedgerTests(unittest.TestCase):
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'ledger';l=Ledger(p);l.reserve('frozen',0,0,600)
            with self.assertRaises(ValueError):Ledger(p).reserve('fresh',STEPS+REPLAY,(STEPS+REPLAY)*8*256,600)
            l.finish('frozen',0,0,1,True)
            with self.assertRaises(Exception):Ledger(p).reserve('frozen',0,0,600)
            self.assertEqual(Ledger(p).snapshot()[0]['actual_cpu'],1)
    def test_failure(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(pathlib.Path(d)/'ledger');l.reserve('frozen',0,0,600)
            with self.assertRaises(ValueError):l.finish('frozen',0,0,601,True)
            self.assertEqual(l.snapshot()[0]['status'],'failed')
class ReviewTests(unittest.TestCase):
    setUp=test58.ReviewTest.setUp
    tearDown=test58.ReviewTest.tearDown
    def make(self,revoked=False):
        from review_app58 import Review
        r=Review(self.root,self.src,self.pin);r.decide('a','uncertain','synthetic test only')
        k=self.root/'key.pem';openssl(['genpkey','-algorithm','ED25519','-out',str(k)]);k.chmod(0o600)
        pub=self.root/'pub.pem';openssl(['pkey','-in',str(k),'-pubout','-out',str(pub)]);pub.chmod(0o600)
        now=int(time.time());reg=dict(scope='flash-source-registry-v1',index_sha256=self.pin,issued=now-10,expires=now+100,keys=[dict(id='test-only',public_key=pub.name,fingerprint=hashlib.sha256(key_der(pub)).hexdigest(),revoked=revoked)])
        p=self.root/'source-registry.json';p.write_bytes(canonical(reg));p.chmod(0o600)
        r.export('test-only','key.pem','signed.json')
        return filehash(p)
    def test_signed_packet(self):
        pin=self.make();r=verify_export(self.root,self.pin,pin,'signed.json')
        self.assertEqual(r['verified_decisions'],1);self.assertEqual(r['training_admission'],0)
    def test_revoked(self):
        pin=self.make(True)
        with self.assertRaises(ValueError):verify_export(self.root,self.pin,pin,'signed.json')
    def test_tamper(self):
        pin=self.make();p=self.root/'signed.json';r=json.loads(p.read_text());r['payload']['decisions'][0]['reason']='changed';p.write_bytes(canonical(r))
        with self.assertRaises(ValueError):verify_export(self.root,self.pin,pin,'signed.json')
    def test_real_gate(self):
        with self.assertRaises(PermissionError):authorize_real_training()
if __name__=='__main__':unittest.main()
