"""Local synthetic test fixtures only. No actual source approvals."""
import base64,hashlib,json,pathlib,tempfile,unittest,os
import torch
from quant58 import FixedLinear
from learn58 import fixtures58,advance,initial
from model import Tokenizer,collate,EOS
from review_app58 import Review,digest
from review55 import openssl
from review53 import canonical
from ledger54 import filehash
class Learning(unittest.TestCase):
    def test_disjoint_pairs(self):
        rows=fixtures58();groups={s:{tuple(r['pair']) for r in rows if r['split']==s} for s in ('train','validation','holdout')}
        self.assertEqual([len(x) for x in groups.values()],[32,16,16])
        self.assertEqual(sum(map(len,groups.values())),len(set.union(*groups.values())))
    def test_guard(self):
        m,o,r=initial()
        with self.assertRaises(ValueError):advance(m,o,r,fixtures58(),0,1)
        with self.assertRaises(ValueError):advance(m,o,r,[x for x in fixtures58() if x['split']=='train'],400,401)
    def test_eos(self):
        for r in fixtures58():
            x,y=collate([r],Tokenizer(),256);self.assertEqual(int(y.eq(EOS).sum()),1)
class Integer(unittest.TestCase):
    def test_shape_invariance(self):
        try:torch._int_mm(torch.ones(8,128,dtype=torch.int8),torch.ones(128,128,dtype=torch.int8))
        except (RuntimeError,NotImplementedError,AttributeError):self.skipTest('integer kernel unavailable')
        torch.manual_seed(58);m=FixedLinear(torch.nn.Linear(128,128),.03)
        x=torch.randn(1,17,128);a=m(x);b=torch.cat([m(x[:,i:i+1]) for i in range(17)],1)
        self.assertTrue(torch.equal(a,b))
    def test_bad_scale(self):
        with self.assertRaises(ValueError):FixedLinear(torch.nn.Linear(8,8),0)
class ReviewTest(unittest.TestCase):
    def setUp(self):
        import pyarrow as pa,pyarrow.parquet as pq
        self.tmp=tempfile.TemporaryDirectory();p=pathlib.Path(self.tmp.name);self.root=p/'private';self.root.mkdir(mode=0o700);self.src=p/'source';self.src.mkdir()
        rows=[dict(message_id='p',parent_id=None,message_tree_id='g',text='Synthetic prompt',role='prompter'),dict(message_id='a',parent_id='p',message_tree_id='g',text='Synthetic response',role='assistant')]
        for split in ('train','validation'):pq.write_table(pa.Table.from_pylist(rows),self.src/(split+'.parquet'))
        (self.src/'LICENSE').write_text('Apache License Version 2.0');(self.src/'README.md').write_text('test')
        (self.src/'metadata.json').write_text(json.dumps({'id':'OpenAssistant/oasst1','sha':'a'*40,'cardData':{'license':'apache-2.0'}}))
        m=dict(schema='flash-candidate-v1',source='OpenAssistant/oasst1',revision='a'*40,license='Apache-2.0',status='quarantine',training_admission=0,final_evaluation_admission=0,files={f.name:dict(bytes=f.stat().st_size,sha256=filehash(f)) for f in self.src.iterdir()})
        item=dict(id='a',tree='g',split='train',prompt_sha256=digest(b'Synthetic prompt'),answer_sha256=digest(b'Synthetic response'))
        f=self.root/'index.json';f.write_bytes(canonical(dict(schema='flash-private-source-review-v1',source_manifest=m,items=[item])));f.chmod(0o600)
        self.pin=filehash(f)
    def tearDown(self):self.tmp.cleanup()
    def test_review(self):
        r=Review(self.root,self.src,self.pin);self.assertEqual(r.next_id(),'a')
        self.assertEqual(r.show('a')['answer'],'Synthetic response')
        r.decide('a','uncertain','test fixture');r=Review(self.root,self.src,self.pin)
        self.assertEqual(r.status()['pending'],0);self.assertIsNone(r.next_id())
        k=self.root/'key.pem';openssl(['genpkey','-algorithm','ED25519','-out',str(k)]);k.chmod(0o600)
        e=r.export('test-only','key.pem','signed.json');self.assertEqual(e['training_admission'],0)
        packet=json.loads((self.root/'signed.json').read_text());pub=self.root/'pub.pem';openssl(['pkey','-in',str(k),'-pubout','-out',str(pub)])
        msg=self.root/'message';msg.write_bytes(canonical(packet['payload']));sig=self.root/'sig';sig.write_bytes(base64.b64decode(packet['signature_b64']))
        openssl(['pkeyutl','-verify','-pubin','-inkey',str(pub),'-rawin','-in',str(msg),'-sigfile',str(sig)])
    def test_source_tamper(self):
        (self.src/'README.md').write_text('changed')
        with self.assertRaises(ValueError):Review(self.root,self.src,self.pin)
    def test_pin(self):
        with self.assertRaises(ValueError):Review(self.root,self.src,'b'*64)
if __name__=='__main__':unittest.main()
