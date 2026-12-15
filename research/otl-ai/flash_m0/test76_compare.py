"""Synthetic artifact regression tests; no training or optimizer construction."""
import hashlib
import json
import pathlib
import tempfile
import unittest
import torch
from safetensors.torch import save_file
import compare76 as c
import language76 as l
import pairs69 as p

def write(path,value):
    path.write_text(json.dumps(value,sort_keys=True))

def hashes(root):
    paths=sorted(z for z in root.rglob('*') if z.is_file() and z.name!='SHA256SUMS')
    (root/'SHA256SUMS').write_text(''.join(hashlib.sha256(z.read_bytes()).hexdigest()+'  '+str(z.relative_to(root))+'\n' for z in paths))

class ReplicationGate(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.a,self.b=[pathlib.Path(self.temp.name)/z for z in ('a','b')]
        self.scope={'work':l.WORK}
        sh=p.digest(self.scope)
        for root,replica in ((self.a,'a'),(self.b,'b')):
            root.mkdir()
            write(root/'scope.json',self.scope)
            write(root/'replica.json',dict(replica=replica,scope=sh,optimizer_updates=11960,recovery_updates=40,positions=24576000))
            write(root/'ledger.json',[dict(arm=arm,primary_updates=5980,replay_updates=20,positions=12288000,cpu=1.,status='complete') for arm in l.ARMS])
            for arm in l.ARMS:
                folder=root/arm
                folder.mkdir()
                model={str(i):torch.tensor([float(i)]) for i in range(13)}
                for file,step in [('resume.pt',5960),('checkpoint.pt',5980)]:
                    state={i:dict(step=torch.tensor(float(step)),exp_avg=torch.zeros(1),exp_avg_sq=torch.zeros(1)) for i in range(13)}
                    torch.save(dict(model=model,optimizer={'state':state},rng=torch.tensor([1,2],dtype=torch.uint8),arm=arm,scope=sh,step=step),folder/file)
                save_file(model,str(folder/'weights.safetensors'))
                write(folder/'trace.json',[[0,1,2]])
                write(folder/'benchmark.json',dict(parameters=329977,recovery_bit_exact=True,recovery_losses=[[1.]*20,[1.]*20],panels={'fixture':{'predictions':[[1,0,0]]}},probe_scores=[1.]))
            hashes(root)
        self.folder=self.b/l.ARMS[0]
    def change_state(self,key):
        path=self.folder/'checkpoint.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        if key=='rng':state[key][0]=3
        elif key=='model':state[key]['0'][0]=3
        else:state['optimizer']['state'][0]['exp_avg'][0]=3
        torch.save(state,path)
        hashes(self.b)
    def test_exact(self):
        r=c.compare(self.a,self.b)
        self.assertTrue(r['replication_passed'])
        self.assertEqual(r['optimizer_updates'],0)
    def test_rng_drift(self):
        self.change_state('rng')
        with self.assertRaisesRegex(ValueError,'cross-runner exact'):c.compare(self.a,self.b)
    def test_weight_drift(self):
        self.change_state('model')
        with self.assertRaisesRegex(ValueError,'cross-runner exact'):c.compare(self.a,self.b)
    def test_optimizer_drift(self):
        self.change_state('optimizer')
        with self.assertRaisesRegex(ValueError,'cross-runner exact'):c.compare(self.a,self.b)
    def test_prediction_drift(self):
        path=self.folder/'benchmark.json'
        z=json.loads(path.read_bytes())
        z['panels']['fixture']['predictions'][0][2]=1
        write(path,z)
        hashes(self.b)
        with self.assertRaisesRegex(ValueError,'prediction and structural equality'):c.compare(self.a,self.b)
    def test_recovery_drift(self):
        path=self.folder/'benchmark.json'
        z=json.loads(path.read_bytes())
        z['recovery_losses'][1][0]=2.
        write(path,z)
        hashes(self.b)
        with self.assertRaisesRegex(ValueError,'recovery'):c.compare(self.a,self.b)
    def test_hash_tampering(self):
        (self.folder/'trace.json').write_text('tampered')
        with self.assertRaisesRegex(ValueError,'hash'):c.compare(self.a,self.b)
    def test_budget_drift(self):
        path=self.b/'ledger.json'
        z=json.loads(path.read_bytes())
        z[0]['positions']+=2048
        write(path,z)
        hashes(self.b)
        with self.assertRaisesRegex(ValueError,'ledger'):c.compare(self.a,self.b)
