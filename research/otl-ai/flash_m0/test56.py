import base64,json,pathlib,unittest
import torch
from batch55 import fixtures,batch_data,init
from memory56 import schedule,gradient
from model import EOS
from review56 import verify_items,authorize_real_training
from review55 import openssl
from review53 import sha,canonical
from ledger54 import filehash
import test55
class MemoryTests(unittest.TestCase):
    def test_schedule(self):
        rows=fixtures(1024);a=schedule(rows);self.assertEqual(a,schedule(rows))
        self.assertNotEqual(a,schedule(rows,56002))
        self.assertEqual(sorted(i for g in a for i in g),list(range(32)))
        self.assertTrue(all(len(g)==8 for g in a))
    def test_scope(self):
        rows=fixtures(1024);rows[0]['answer']='arbitrary'
        with self.assertRaises(ValueError):schedule(rows)
    def test_weighted_gradient(self):
        torch.set_num_threads(2);rows=fixtures(1024);g=min(schedule(rows),key=lambda a:max(len(rows[i]['prompt'])+len(rows[i]['answer']) for i in a))
        x,y=batch_data([rows[i] for i in g],1024)
        m=init(1024);a,p=gradient(m,x,y,8,False);grads={k:v.grad.clone() for k,v in m.named_parameters()}
        b,q=gradient(m,x,y,2,True);self.assertAlmostEqual(a,b,places=5);self.assertLessEqual(q,p)
        for k,v in m.named_parameters():torch.testing.assert_close(v.grad,grads[k],atol=1e-5,rtol=1e-4)
    def test_eos_reject(self):
        rows=fixtures(1024);x,y=batch_data(rows[:8],1024);y[y==EOS]=-100
        with self.assertRaises(ValueError):gradient(init(1024),x,y,2,False)
class ItemsTests(unittest.TestCase):
    setUp=test55.ReviewTests.setUp
    tearDown=test55.ReviewTests.tearDown
    write=test55.ReviewTests.write
    def bundle(self,revoked=()):
        p=self.root/'revocations.json';self.write('revocations.json',dict(registry_sha256=self.pin,issued=100,expires=200,revoked_fingerprints=list(revoked)));p.chmod(0o600)
        pin=filehash(p);records=[]
        for k in self.keys[:2]:
            name=k['id'];payload=dict(scope='flash-item-review-v1',signer=name,bindings=self.bind,registry_sha256=self.pin,revocation_sha256=pin,issued=100,expires=200,
                decisions=[dict(id=r['id'],item_sha256=sha(r),approved=True,reason='unit test only') for r in self.rows])
            msg=pathlib.Path(self.tmp.name)/'msg';msg.write_bytes(canonical(payload))
            sig=openssl(['pkeyutl','-sign','-inkey',str(pathlib.Path(self.tmp.name)/f'{name}.pem'),'-rawin','-in',str(msg)])
            records.append(dict(payload=payload,signature_b64=base64.b64encode(sig).decode()))
        self.write('item-reviews.json',records);(self.root/'item-reviews.json').chmod(0o600)
        return pin,records
    def test_all_items(self):
        pin,_=self.bundle();r=verify_items(self.root,self.pin,pin,self.bind,150)
        self.assertEqual(r['item_decisions'],600);self.assertEqual(r['training_admission'],0)
    def test_missing_item(self):
        pin,r=self.bundle();r[0]['payload']['decisions'].pop();self.write('item-reviews.json',r)
        with self.assertRaises(ValueError):verify_items(self.root,self.pin,pin,self.bind,150)
    def test_revoked(self):
        pin,_=self.bundle([self.keys[0]['fingerprint']])
        with self.assertRaises(ValueError):verify_items(self.root,self.pin,pin,self.bind,150)
    def test_tamper(self):
        pin,r=self.bundle();r[0]['payload']['decisions'][0]['reason']='changed';self.write('item-reviews.json',r)
        with self.assertRaises(ValueError):verify_items(self.root,self.pin,pin,self.bind,150)
    def test_missing_reviewer(self):
        pin,r=self.bundle();self.write('item-reviews.json',r[:1])
        with self.assertRaises(ValueError):verify_items(self.root,self.pin,pin,self.bind,150)
    def test_pin(self):
        self.bundle()
        with self.assertRaises(ValueError):verify_items(self.root,self.pin,'c'*64,self.bind,150)
    def test_blocked(self):
        with self.assertRaises(PermissionError):authorize_real_training()
if __name__=='__main__':unittest.main()
