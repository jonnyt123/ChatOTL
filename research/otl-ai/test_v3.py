import concurrent.futures, json, tempfile, unittest
from pathlib import Path
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.exceptions import InvalidSignature
import nano_v2 as n
import experiment_v3 as e
from flash_v3 import encode
from commerce_v3 import Gateway, approved_registry, Denied

class Tests(unittest.TestCase):
    def test_data(self):
        tr,te,ood=e.datasets(); groups=[{r['prompt'] for r in s} for s in (tr,te,ood)]; self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        tok=e.Tokenizer.fit(tr); self.assertNotIn('silver',tok.lookup)
        for s in ['red fox','silver fox','héllo 世界','']: self.assertEqual(tok.decode(tok.encode(s)),s)
        x,y=e.batch([tr[0]],tok); self.assertEqual(y[0,0],n.PAD); self.assertEqual(y[0,-1],n.EOS)
    def test_weights(self):
        for d in ['resumed-v2','larger-v3']:
            p=Path(d); report=json.loads((p/'manifest.json').read_text()); self.assertFalse(report['production_ready'])
            for f,v in report['files'].items(): self.assertEqual(n.sha((p/f).read_bytes()),v if isinstance(v,str) else v['sha256'])
        self.assertEqual(json.loads(Path('resumed-v2/manifest.json').read_text())['resumed_from'],1000)
    def test_flash_mask(self):
        class T:
            eos_token_id=999
            def encode(self,s,add_special_tokens=False): return list(s.encode())
        r=encode({'prompt':'Hi','answer':'Yes'},T()); self.assertEqual(r['labels'][-4:],[89,101,115,999]); self.assertTrue(all(x==-100 for x in r['labels'][:-4]))
    def test_signed(self):
        key=Ed25519PrivateKey.generate(); raw=b'{"schema":1,"models":{}}'; sig=key.sign(raw); pub=key.public_key().public_bytes_raw(); self.assertEqual(approved_registry(raw,sig,pub),{})
        with self.assertRaises(InvalidSignature): approved_registry(raw+b' ',sig,pub)
    def test_concurrent_and_revocation(self):
        model=dict(status='approved',quality_passed=True,safety_passed=True,license_reviewed=True,plans=['pro'],max_tokens=10,provider_model='fixture')
        with tempfile.TemporaryDirectory() as d:
            g=Gateway(str(Path(d)/'ledger.db'),b'x'*32,{'fixture':model},{'pro':10,'free':0}); g.set_plan('a','pro'); key=g.issue('a')
            def call(i):
                try: return g.reserve(key,str(i),'fixture',6,b'prompt')
                except Denied: return 'denied'
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex: out=list(ex.map(call,range(8)))
            self.assertEqual(out.count(('a','fixture')),1); self.assertEqual(out.count('denied'),7)
            i=str(out.index(('a','fixture'))); self.assertIsNone(g.reserve(key,i,'fixture',6,b'prompt'))
            with self.assertRaises(Denied): g.reserve(key,i,'fixture',6,b'other')
            g.settle('a',i,2); self.assertEqual(g.reserve(key,'new','fixture',8,b'prompt'),('a','fixture'))
            g.revoke(key)
            with self.assertRaises(Denied): g.reserve(key,'x','fixture',1,b'prompt')
if __name__=='__main__': unittest.main()
