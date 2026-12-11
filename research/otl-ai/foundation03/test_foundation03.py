import tempfile, unittest, torch
from corpus import Corpus
from migrate import migrate

class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.c=Corpus(':memory:'); self.base=dict(source='test-fixture',url='https://example.org/source',license='CC0-1.0',rights_evidence='https://example.org/license',upstream_id='fixture',revision='fixture',split='validation')
        self.body=' '.join('word'+str(i) for i in range(150))
    def tearDown(self): self.c.db.close()
    def test_exact_and_late_holdout(self):
        self.assertTrue(self.c.add(dict(self.base,text=self.body)))
        self.assertFalse(self.c.add(dict(self.base,text=self.body.upper(),split='train')))
        self.assertTrue(self.c.add(dict(self.base,text=' '.join('other'+str(i) for i in range(50)),split='train')))
        with self.assertRaises(ValueError): self.c.add(dict(self.base,text=self.body))
    def test_near(self):
        self.assertTrue(self.c.add(dict(self.base,text=self.body)))
        # Appending one word is a near duplicate; actual candidate recall measured here.
        self.assertFalse(self.c.add(dict(self.base,text=self.body+' extra',split='train')))
        self.assertEqual(self.c.manifest()['rejections']['near'],1)
    def test_rights(self):
        with self.assertRaises(ValueError): self.c.add(dict(self.base,text=self.body,license='unknown'))
        with self.assertRaises(ValueError): self.c.add(dict(self.base,text=self.body,license='Public-Domain'))
    def test_balancing(self):
        for source,i in [('a',0),('a',1),('b',2)]: self.c.add(dict(self.base,source=source,text=' '.join(f'{i}word{j}' for j in range(50)),split='train'))
        first=list(self.c.balanced(12));self.assertEqual(first,list(self.c.balanced(12)));self.assertEqual(len({k for k,_ in first}),3)
        self.assertTrue(first[1][1].startswith('2word'))

class MigrationTests(unittest.TestCase):
    def spec(self):
        old=[i.to_bytes(2,'big').hex() for i in range(772)]
        new=old+[old[0]+old[i] for i in range(256)]
        return old,new,[[0,i] for i in range(256)]
    def test_migrate_and_train(self):
        old,new,parts=self.spec(); torch.manual_seed(4)
        p=torch.randn(772,8); m=torch.randn_like(p); v=torch.rand_like(p); step=torch.tensor(20.)
        t={'embedding':p,'exp_avg':m,'exp_avg_sq':v,'step':step}
        o=migrate(t,old,new,['embedding'],['exp_avg','exp_avg_sq'],parts)
        self.assertEqual(o['embedding'].shape,(1028,8));self.assertTrue(torch.equal(o['embedding'][:772],p));self.assertTrue(torch.equal(o['exp_avg'][:772],m));self.assertEqual(o['exp_avg'][772:].abs().sum(),0);self.assertEqual(o['step'],step)
        param=torch.nn.Parameter(o['embedding'].clone()); opt=torch.optim.AdamW([param]);opt.state[param]={'step':step.clone(),'exp_avg':o['exp_avg'].clone(),'exp_avg_sq':o['exp_avg_sq'].clone()}
        before=param.detach().clone();loss=param[772:].square().mean();loss.backward();opt.step();self.assertFalse(torch.equal(before,param));self.assertTrue(torch.isfinite(param).all())
    def test_reject(self):
        old,new,parts=self.spec(); t={'p':torch.zeros(772,2),'m':torch.zeros(772,2),'unknown':torch.zeros(772)}
        with self.assertRaises(ValueError): migrate(t,old,new,['p'],['m'],parts)
        with self.assertRaises(ValueError): migrate(t,old,new[::-1],['p'],['m'],parts)

class AdditionalTests(unittest.TestCase):
    def test_archive_and_corruption(self):
        import hashlib,zipfile
        from pathlib import Path
        from verify_archive import verify
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.zip'; content=b'checkpoint fixture'
            with zipfile.ZipFile(p,'w') as z:z.writestr('root/member',content)
            h=hashlib.sha256(p.read_bytes()).hexdigest(); m={'member':hashlib.sha256(content).hexdigest()}
            self.assertEqual(verify(p,h,m)['verified_members'],m)
            with self.assertRaises(ValueError):verify(p,h,{'member':'0'*64})
            with self.assertRaises(ValueError):verify(p,'0'*64,m)
    def test_bounded_export(self):
        from acquire import export
        from pathlib import Path
        import json
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.jsonl';self.assertEqual(export(iter([{'text':'real fixture one'},{'text':'fixture two'}]),'validation',1,p),1)
            row=json.loads(p.read_text());self.assertEqual(row['split'],'validation');self.assertEqual(row['upstream_id'],'validation:0')
            with self.assertRaises(FileExistsError):export([], 'validation',1,p)
    def test_token_accounting(self):
        from packing import balanced_tokens,token_manifest
        c=Corpus(':memory:')
        try:
            for i,s in enumerate(['a','b','a','b']):
                c.add(dict(text=' '.join(f'{i}word{j}' for j in range(30+i)),source=s,url='https://example.org',license='CC0-1.0',rights_evidence='https://example.org',upstream_id=str(i),revision='fixture',split='train'))
            rows=list(balanced_tokens(c,lambda text:[2]*len(text.split()),0,1,{'a':1,'b':1}))
            m=token_manifest(rows);self.assertEqual(sum(x['tokens_including_boundaries'] for x in m.values()),134)
            self.assertEqual(sum(x['documents'] for x in m.values()),4)
            with self.assertRaises(ValueError): token_manifest(rows+rows)
        finally:c.db.close()

if __name__=='__main__':unittest.main()
