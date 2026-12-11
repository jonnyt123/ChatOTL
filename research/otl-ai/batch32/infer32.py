"""Standalone local inference for all Batch32 candidates and extra qualification."""
import argparse, json, re, time
from pathlib import Path
import torch
import train31 as b
import train32 as t
import copy32 as c
ROOT=t.ROOT
MODELS=['parent','half','pre','instruction','replay','copy-control','copy-pointer']
# Authored after training, before this evaluation; no further training uses these.
PROBES=[('The receipt lists the frame as code ZX-19 and the handle as AX-41. Which code identifies the frame?','ZX-19.','copy'),('The receipt lists the frame as code ZX-19 and the handle as code AX-41. What did the frame cost?','Unknown.','missing'),('User: Please remember my parcel number J7K2. Assistant: Certainly. User: What was the parcel number?','J7K2.','memory'),('Case note: reference for the dolly is 8046. The cart has reference 9911. Give the reference for the cart.','9911.','copy'),('Case note: reference for the dolly is 8046. What is its weight?','Unknown.','missing'),('User: My locker combination is AR82. Assistant: I understand. User: Repeat the combination.','AR82.','memory'),('The shelf marked QP-66 contains notebooks. Another shelf is marked LM-70. Which marking is on the notebook shelf?','QP-66.','copy'),('The shelf marked QP-66 contains notebooks. How many notebooks are on it?','Unknown.','missing'),('User: My booking reference is VZ15. Assistant: Okay. User: Which reference did I just give you?','VZ15.','memory'),('Inventory: the clamp carries label Z45X; the vise carries label A55Q. Read the vise label.','A55Q.','copy'),('Inventory: the clamp carries label Z45X. When was it purchased?','Unknown.','missing'),('User: Keep the cabinet identifier C9P4 in mind. Assistant: Noted. User: Tell me the cabinet identifier.','C9P4.','memory')]
def load(name,fmt,tok):
    folder=t.OLD/'continued' if name=='parent' else ROOT/name
    return c.load('pointer' if name=='copy-pointer' else 'control',tok.size,folder/f'{fmt}.safetensors')
@torch.inference_mode()
def generate(m,tok,prompt,continuation=False,limit=60):
    ids=[b.BOS]+tok.encode(prompt)+([] if continuation else [b.SEP]);assert len(ids)<b.CONTEXT;out=[];begin=time.perf_counter();ended=False
    for _ in range(min(limit,b.CONTEXT-len(ids))):
        token=int(m(torch.tensor([ids]))[0,-1].argmax());
        if token==b.EOS:ended=True;break
        out.append(token);ids.append(token)
    return {'text':tok.decode(out),'tokens':len(out),'eos':ended,'seconds':time.perf_counter()-begin}
def benchmark(tok):
    data=t.read(ROOT/'copy-data.json');codes=lambda rows:{v for p,a,t in rows for v in re.findall(r'\b[A-Z]{2}\d{2}\b',p)};assert not codes(data['train'])&codes(data['heldout']);assert not {p for p,a,t in PROBES}&{p for p,a,t in data['train']+data['heldout']};report={}
    for n in MODELS:
        report[n]={}
        for fmt in ('fp32','int8'):
            m=load(n,fmt,tok);assert m.head.weight is m.emb.weight;assert all(torch.isfinite(p).all() for p in m.parameters());x=torch.tensor([[b.BOS,12,34,b.SEP,56,78]]);y=torch.tensor([[b.BOS,12,34,b.SEP,56,90]])
            with torch.inference_mode():
                torch.testing.assert_close(m(x)[:,:5],m(y)[:,:5],atol=2e-5,rtol=2e-5)
                if n=='copy-pointer':
                    z=torch.tensor([[b.BOS,12,34,56]]);h=m.norm(m.blocks(m.emb(z)+m.pos(torch.arange(z.shape[1]))));torch.testing.assert_close(m(z),m.head(h).log_softmax(-1),atol=2e-5,rtol=2e-5);torch.testing.assert_close(m(x).exp().sum(-1),torch.ones_like(x,dtype=torch.float32),atol=2e-5,rtol=2e-5)
            generate(m,tok,PROBES[0][0]);rows=[]
            for p,a,task in PROBES:
                r=generate(m,tok,p);rows.append(dict(prompt=p,expected=a,task=task,exact=r['eos'] and r['text'].strip().casefold()==a.casefold(),**r))
            sec=sum(x['seconds'] for x in rows);n_tokens=sum(x['tokens'] for x in rows);report[n][fmt]={'exact':sum(x['exact'] for x in rows),'total':len(rows),'tokens':n_tokens,'seconds':sec,'tokens_per_second':n_tokens/sec,'results':rows};print(n,fmt,report[n][fmt]['exact'],round(n_tokens/sec,1),flush=True)
    for n in ['copy-control','copy-pointer']:
        d=ROOT/n;r=t.read(d/'training.json');assert r['recovery_exact'] and r['state']==b.sha(d/'state.safetensors');assert (d/'int8.safetensors').stat().st_size<(d/'fp32.safetensors').stat().st_size*.3
    (ROOT/'extra-benchmark.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,default='copy-pointer');p.add_argument('--format',choices=['fp32','int8'],default='int8');p.add_argument('--prompt');p.add_argument('--continue-text',action='store_true');a=p.parse_args();torch.set_num_threads(3);torch.use_deterministic_algorithms(True);tok=b.BPE(t.read(ROOT/'tokenizer.json'))
    if a.prompt is None:benchmark(tok)
    else:
        if len(tok.encode(a.prompt))>b.CONTEXT-3:p.error('prompt exceeds context window')
        print(generate(load(a.model,a.format,tok),tok,a.prompt,a.continue_text)['text'])
