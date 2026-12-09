import unittest
from fastapi.testclient import TestClient
from serve import create_app
class ApiTests(unittest.TestCase):
    def test_contract(self):
        secret='x'*32; client=TestClient(create_app('checkpoints/nano-int8.safetensors',secret)); path='/v1/chat/completions'; body={'model':'otl-nano-experimental','messages':[{'role':'user','content':'Q: 1 + 1?\nA: '}]}; auth={'Authorization':'Bearer '+secret}
        self.assertEqual(client.post(path,json=body).status_code,401)
        self.assertEqual(client.post(path,json={**body,'model':'other'},headers=auth).status_code,400)
        r=client.post(path,json=body,headers=auth); self.assertEqual(r.status_code,200); self.assertTrue(r.json()['choices'][0]['message']['content'])
        r=client.post(path,json={**body,'stream':True},headers=auth); self.assertEqual(r.status_code,200); self.assertIn('data: [DONE]',r.text); self.assertIn('"finish_reason": "stop"',r.text)
if __name__=='__main__': unittest.main()
