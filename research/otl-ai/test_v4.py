import json,unittest
from pathlib import Path
import httpx
import nano_v2 as n
import resume_v4 as r
from gateway_v4 import complete,Uncertain

class Tests(unittest.TestCase):
    def test_curriculum(self):
        tr,te,old,new=r.curriculum(); groups=[{x['prompt'] for x in g} for g in (tr,te,old,new)]; self.assertEqual(sum(map(len,groups)),len(set.union(*groups))); self.assertTrue(all(x['authorized'] for x in tr))
    def test_weights(self):
        for d in ('nano-v4','larger-v4'):
            p=Path(d); report=json.loads((p/'manifest.json').read_text()); self.assertFalse(report['production_ready'])
            for f,v in report['files'].items(): self.assertEqual(n.sha((p/f).read_bytes()),v if isinstance(v,str) else v['sha256'])
    def test_provider(self):
        data={'choices':[{'finish_reason':'stop','message':{'content':'yes'}}],'usage':{'prompt_tokens':2,'completion_tokens':1,'total_tokens':3}}
        def run(d,status=200):
            with httpx.Client(transport=httpx.MockTransport(lambda req:httpx.Response(status,json=d))) as c: return complete(c,'https://example.invalid/v1/chat/completions','test','fixture',[],4,10)
        self.assertEqual(run(data),('yes',3)); data['usage']['total_tokens']=99
        with self.assertRaises(Uncertain): run(data)
        with self.assertRaises(Uncertain): run({},503)
    def test_redirect(self):
        with httpx.Client(transport=httpx.MockTransport(lambda req:httpx.Response(302,headers={'location':'https://other.invalid'}))) as c:
            with self.assertRaises(Uncertain): complete(c,'https://example.invalid/v1/chat/completions','test','fixture',[],4,10)
if __name__=='__main__': unittest.main()
