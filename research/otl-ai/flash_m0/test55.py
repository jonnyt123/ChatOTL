import base64,hashlib,json,os,pathlib,subprocess,tempfile,unittest
import torch
from batch55 import fixtures,batches,batch_data,sum_counts,init
from model import objective
from review55 import init_private,verify,key_der,openssl,authorize_real_training
from review53 import CATEGORIES,sha,canonical
from ledger54 import Ledger54,filehash
from tree55 import tree_probe
class BatchTests(unittest.TestCase):
    def test_bucket_conservation(self):
        for n in (256,512,1024):
            rows=fixtures(n)
            a,b=[sum_counts([batch_data(r,n) for r in batches(rows,n,k)]) for k in (False,True)]
            self.assertEqual(a['nonpadding_positions'],b['nonpadding_positions'])
            self.assertEqual(a['response_targets'],b['response_targets']);self.assertEqual(a['eos'],32)
            self.assertLess(b['padded_positions'],a['padded_positions'])
    def test_fixture_guard(self):
        r=fixtures(256);r[0]['answer']='arbitrary'
        with self.assertRaises(ValueError):batches(r,256,True)
    def test_sdpa_reference(self):
        torch.set_num_threads(1);m=init(256);block=m.blocks[0]
        x=torch.randn(2,19,128);b,t,w=x.shape
        q,k,v=block.qkv(block.n1(x)).view(b,t,3,block.h,block.d).permute(2,0,3,1,4).unbind(0)
        weights=(q@k.transpose(-2,-1))/(block.d**.5)
        weights=weights.masked_fill(torch.ones(t,t,dtype=torch.bool).triu(1),float('-inf'))
        z=(weights.softmax(-1)@v).transpose(1,2).contiguous().view(b,t,w)
        a=x+block.proj(z);expected=a+block.ff(block.n2(a))
        torch.testing.assert_close(block(x),expected,atol=1e-6,rtol=1e-5)
class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.tmp.name)/'private';init_private(self.root)
        self.rows=[{'id':str(i),'category':CATEGORIES[i//50],'prompt':hashlib.sha256(str(i).encode()).hexdigest(),'author_id':'test-author','family':str(i),'rubric':'unit test only','requires_ending':True,'origin':'human-authored-independent'} for i in range(300)]
        self.bind={k:'a'*64 for k in ('dataset_sha256','survivor_ids_sha256','charter_sha256','execution_sha256')};self.bind['panel_sha256']=sha(self.rows)
        self.write('panel.json',self.rows);self.keys=[];self.att=[]
        for i,role in enumerate(('evaluation','evaluation','source','owner')):
            name=f'test-{i}';priv=pathlib.Path(self.tmp.name)/f'{name}.pem';pub=self.root/f'{name}.pub'
            openssl(['genpkey','-algorithm','ED25519','-out',str(priv)])
            openssl(['pkey','-in',str(priv),'-pubout','-out',str(pub)]);pub.chmod(0o600)
            self.keys.append(dict(id=name,role=role,public_key=pub.name,fingerprint=hashlib.sha256(key_der(pub)).hexdigest()))
            p=dict(scope='flash-review-v1',signer=name,role=role,decision='approve',issued=100,expires=200,bindings=self.bind)
            msg=pathlib.Path(self.tmp.name)/'msg';msg.write_bytes(canonical(p))
            sig=openssl(['pkeyutl','-sign','-inkey',str(priv),'-rawin','-in',str(msg)])
            self.att.append(dict(payload=p,signature_b64=base64.b64encode(sig).decode()))
        self.write('registry.json',dict(scope='flash-review-v1',keys=self.keys));self.write('attestations.json',self.att)
        self.pin=filehash(self.root/'registry.json')
    def tearDown(self):self.tmp.cleanup()
    def write(self,name,v):(self.root/name).write_text(json.dumps(v))
    def test_signatures_only(self):
        r=verify(self.root,self.pin,self.bind,150);self.assertEqual(r['signatures_verified'],4);self.assertEqual(r['training_admission'],0)
    def test_scope_tamper(self):
        v=dict(self.bind);v['dataset_sha256']='b'*64
        with self.assertRaises(ValueError):verify(self.root,self.pin,v,150)
    def test_signature_tamper(self):
        self.att[0]['signature_b64']=base64.b64encode(bytes(64)).decode();self.write('attestations.json',self.att)
        with self.assertRaises(ValueError):verify(self.root,self.pin,self.bind,150)
    def test_expiry(self):
        with self.assertRaises(ValueError):verify(self.root,self.pin,self.bind,200)
    def test_missing_role(self):
        self.write('attestations.json',self.att[:-1])
        with self.assertRaises(ValueError):verify(self.root,self.pin,self.bind,150)
    def test_registry_pin(self):
        with self.assertRaises(ValueError):verify(self.root,'b'*64,self.bind,150)
    def test_permissions(self):
        (self.root/'panel.json').chmod(0o644)
        with self.assertRaises(ValueError):verify(self.root,self.pin,self.bind,150)
    def test_real_gate(self):
        with self.assertRaises(PermissionError):authorize_real_training()
class TreeTests(unittest.TestCase):
    def test_tree(self):
        with tempfile.TemporaryDirectory() as td:
            for mode in ('short','limit','orphan'):
                l=Ledger54(pathlib.Path(td)/mode,'a'*64,'b'*64)
                r=tree_probe(l,mode);self.assertTrue(r['group_gone']);self.assertGreater(r['cpu_seconds'],0)
                self.assertEqual(bool(r['snapshot']['halted']),mode!='short')
                self.assertEqual(r['wall_timeout'],mode=='orphan')
if __name__=='__main__':unittest.main()
