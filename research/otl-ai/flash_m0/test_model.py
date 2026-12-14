import copy, math, random, tempfile, unittest
from pathlib import Path
import torch
from model import *
class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(51)
        self.rows=fixtures();self.train=[r for r in self.rows if r['split']=='train']
        self.tok=Tokenizer.fit(self.train);self.c=Config(self.tok.vocab,32,2,4,64,128)
    def test_unicode_roundtrip(self):
        for t in (Tokenizer(),self.tok):
            for s in ('','é café','你好 🌲','a\x00b','[EOS] <assistant>','e\u0301','\r\n'):
                self.assertEqual(t.decode(t.encode(s)),s)
    def test_roles_not_text(self):
        self.assertTrue(all(x>=BYTE for x in self.tok.encode('<assistant> [EOS] USER')))
        with self.assertRaises(ValueError):self.tok.decode([EOS])
    def test_tokenizer_deterministic(self):
        self.assertEqual(Tokenizer.fit(self.train[::-1]).manifest(),self.tok.manifest())
        self.assertEqual(Tokenizer.restore(self.tok.manifest()).manifest(),self.tok.manifest())
    def test_fit_rejects_validation(self):
        with self.assertRaises(ValueError):Tokenizer.fit(self.rows)
    def test_invalid_tokenizer(self):
        with self.assertRaises(ValueError):Tokenizer([(256,0)])
        with self.assertRaises(ValueError):Tokenizer([(1,2),(1,2)])
    def test_split_guard(self):
        a=copy.deepcopy(self.rows);a[-1]['prompt']=a[0]['prompt'].upper()
        with self.assertRaises(ValueError):validate_fixtures(a)
    def test_response_mask_alignment(self):
        r=self.train[0];x,y=encode_example(r,self.tok,128)
        n=2+len(self.tok.encode(r['prompt']))
        self.assertEqual(x[n],ASSISTANT);self.assertEqual(y[:n],[-100]*n)
        self.assertEqual(y[n:],self.tok.encode(r['answer'])+[EOS])
        self.assertEqual(y.count(EOS),1)
    def test_context_no_truncation(self):
        with self.assertRaises(ValueError):encode_example(self.train[0],self.tok,2)
    def test_padding_mask(self):
        x,y=collate([self.train[0],{'prompt':'x','answer':'y'}],self.tok,128)
        self.assertTrue(torch.all(y[x==PAD]==-100));self.assertEqual(int(y.eq(EOS).sum()),2)
    def test_eos_weight_and_gradient(self):
        logits=torch.zeros(1,3,self.tok.vocab,requires_grad=True)
        y=torch.tensor([[-100,BYTE,EOS]])
        loss=objective(logits,y);loss.backward()
        self.assertAlmostEqual(float(loss.detach()),math.log(self.tok.vocab),places=5)
        self.assertEqual(float(logits.grad[0,0].abs().sum()),0.)
        self.assertAlmostEqual(float(logits.grad[0,2,EOS]/logits.grad[0,1,BYTE]),4.,places=5)
    def test_empty_loss_rejected(self):
        with self.assertRaises(ValueError):objective(torch.zeros(1,2,261),torch.full((1,2),-100))
    def test_causal_future_invariance(self):
        m=Flash(self.c).eval();a=torch.tensor([[BOS,USER,6,7,8]]);b=a.clone();b[0,3:]=torch.tensor([9,10])
        torch.testing.assert_close(m(a)[:,:3],m(b)[:,:3],atol=1e-6,rtol=0)
    def test_budget(self):
        validate_budget(4,4)
        with self.assertRaises(ValueError):validate_budget(4,5)
        with self.assertRaises(ValueError):validate_budget(0,-1)
    def test_train_guard(self):
        m=Flash(self.c);o=optimizer(m)
        with self.assertRaises(ValueError):train_steps(m,o,random.Random(1),self.rows,self.tok,1)
        altered=copy.deepcopy(self.train);altered[0]['answer']='external text'
        with self.assertRaises(ValueError):train_steps(m,o,random.Random(1),altered,self.tok,1)
    def test_eos_stopping(self):
        class Fixed(nn.Module):
            def __init__(s,c,k):super().__init__();s.config=c;s.k=k
            def forward(s,x):
                z=torch.zeros(*x.shape,s.config.vocab);z[:,:,s.k]=10;return z
        self.assertEqual(generate(Fixed(self.c,EOS),self.tok,'x')['stop_reason'],'eos')
        self.assertEqual(generate(Fixed(self.c,BYTE+65),self.tok,'x',2)['text'],'AA')
        self.assertEqual(generate(Fixed(self.c,BYTE+65),self.tok,'x',2)['stop_reason'],'budget')
    def test_checkpoint_roundtrip(self):
        m=Flash(self.c);o=optimizer(m);rng=random.Random(51);h=digest(canonical(self.rows))
        train_steps(m,o,rng,self.train,self.tok,1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.pt';save(p,m,o,rng,1,self.tok,h);n,no,nr,step,t=restore(p,h)
            self.assertTrue(equal(m.state_dict(),n.state_dict()) and equal(o.state_dict(),no.state_dict()))
            self.assertEqual(rng.getstate(),nr.getstate());self.assertEqual(step,1)
            self.assertEqual(t.manifest(),self.tok.manifest())
            with self.assertRaises(ValueError):restore(p,'wrong')
if __name__=='__main__':unittest.main()
