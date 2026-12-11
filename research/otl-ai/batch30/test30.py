"""Local structural qualification; never a production readiness gate."""
import hashlib,json,unittest
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
import train30 as b
import continue30 as c
class Tests(unittest.TestCase):
    def test_disjoint_prompts(self):
        tr={p for p,_,_ in b.TRAIN};te={p for p,_,_ in b.TEST};nov={p for p,_,_ in b.NOVEL};aug={p for p,_,_ in c.AUG}
        self.assertFalse(tr&te or tr&nov or te&nov or aug&te or aug&nov)
    def test_answer_only_loss_alignment(self):
        p,y,_=b.TRAIN[0];x,t=b.batch([(p,y,'test')]);n=len(b.encode(p))+1
        self.assertTrue((t[0,:n]==-100).all());self.assertEqual(x[0,n].item(),2);self.assertEqual(t[0,n:].tolist(),b.encode(y)+[3])
    def test_causal_prefix(self):
        for arch in ['gru','transformer']:
            m=b.load(arch,b.ROOT/f'{arch}-fp32.safetensors')
            with torch.inference_mode():
                x=m(torch.tensor([[1,8,9,10,11]]));y=m(torch.tensor([[1,8,9,14,15]]))
            torch.testing.assert_close(x[:,:3],y[:,:3],rtol=1e-5,atol=1e-6)
    def test_weight_storage(self):
        for arch,folder in [('gru',b.ROOT),('transformer',b.ROOT),('transformer',b.ROOT/'control'),('transformer',b.ROOT/'augment')]:
            fp=folder/f'{arch}-fp32.safetensors';q=folder/f'{arch}-int8.safetensors';self.assertLess(q.stat().st_size,fp.stat().st_size*.3)
            self.assertTrue(any(v.dtype==torch.int8 for v in load_file(str(q)).values()))
            for path in [fp,q]:
                m=b.load(arch,path);self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))
    def test_recovery_report(self):
        r=json.loads((b.ROOT/'benchmark.json').read_text());c1=json.loads((b.ROOT/'continuation.json').read_text())
        self.assertTrue(all(r[a]['recovery_exact'] for a in ['gru','transformer']));self.assertTrue(all(v['recovery_exact'] for v in c1['arms'].values()))
        self.assertEqual(c1['base_sha256'],hashlib.sha256((b.ROOT/'transformer-state.safetensors').read_bytes()).hexdigest())
if __name__=='__main__':torch.set_num_threads(2);unittest.main()
