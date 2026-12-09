"""Original CPU-only language experiment with train-only lexical vocabulary."""
import argparse, collections, json, random, re
from pathlib import Path
import torch
from torch import nn
import nano_v2 as n


def datasets():
    rows=n.corpus()
    def add(task,prompt,answer):
        rows.append(dict(task=task,prompt=prompt,answer=answer,source='OTL original templates v3',license='CC0-1.0',authorized=True))
    for i in range(100):
        add('subtraction',f'{i+20}-{i%20}=',str(i+20-i%20))
        add('multiply',f'{i%10}*{i//10}=',str((i%10)*(i//10)))
    for a in ['red','blue','green','black','white','orange','purple','yellow']:
        for b in ['cat','dog','bird','fish','horse','rabbit','bear','fox']:
            add('language',f'The {b} is {a}. Color?',a)
            add('language',f'The {a} {b} sleeps. Animal?',b)
            add('uppercase',f'Uppercase {a} {b}:',f'{a} {b}'.upper())
    train,test=n.split(rows,128)
    external=[]
    for i in range(40,60):
        external.append(dict(task='addition-ood',prompt=f'{i}+{i%19}=',answer=str(i+i%19)))
    for a in ['silver','gold','pink','brown']:
        for b in ['cat','fox','dog','bird']:
            external.append(dict(task='language-ood',prompt=f'The {b} is {a}. Color?',answer=a))
    return train,test,external

class Tokenizer:
    def __init__(self,pieces):
        self.pieces=list(pieces); self.lookup={p:i+259 for i,p in enumerate(self.pieces)}
    @classmethod
    def fit(cls,rows):
        counts=collections.Counter(w for r in rows for w in re.findall(r'[A-Za-z]+',r['prompt']+r['answer']) if len(w)>=2)
        return cls(sorted(counts,key=lambda w:(-counts[w],w))[:96])
    def encode(self,text):
        out=[]
        for w in re.findall(r'[A-Za-z]+|[^A-Za-z]+',text):
            out.extend([self.lookup[w]] if w in self.lookup else w.encode())
        return out
    def decode(self,ids):
        return b''.join(bytes([i]) if i<256 else self.pieces[i-259].encode() for i in ids).decode(errors='replace')

class Model(n.Model):
    def __init__(self,tok):
        super().__init__(width=128,layers=2,context=128)
        self.emb=nn.Embedding(259+len(tok.pieces),128); nn.init.normal_(self.emb.weight,std=.02)
        self.head=nn.Linear(128,self.emb.num_embeddings,bias=False); self.head.weight=self.emb.weight

def batch(rows,tok):
    seq=[]; labels=[]
    for r in rows:
        p=[n.BOS]+tok.encode(r['prompt']); a=tok.encode(r['answer'])+[n.EOS]
        seq.append(p+a); labels.append([n.PAD]*len(p)+a)
    size=max(map(len,seq))
    return torch.tensor([s+[n.PAD]*(size-len(s)) for s in seq])[:,:-1],torch.tensor([s+[n.PAD]*(size-len(s)) for s in labels])[:,1:]

def loss(m,rows,tok):
    x,y=batch(rows,tok); return nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=n.PAD)

@torch.no_grad()
def score(m,rows,tok):
    m.eval(); stats={}
    for r in rows:
        ids=[n.BOS]+tok.encode(r['prompt']); out=[]
        for _ in range(32):
            logits=m(torch.tensor([ids]))[0,-1]; logits[n.PAD:n.BOS+1]=-float('inf'); i=int(logits.argmax())
            if i==n.EOS: break
            ids.append(i); out.append(i)
        s=stats.setdefault(r['task'],[0,0]); s[0]+=tok.decode(out)==r['answer']; s[1]+=1
    return stats

def train(out,steps):
    if steps<1: raise ValueError('Positive steps required')
    torch.set_num_threads(1); torch.manual_seed(43); torch.use_deterministic_algorithms(True); rng=random.Random(43)
    tr,te,ood=datasets(); tok=Tokenizer.fit(tr); m=Model(tok); opt=torch.optim.AdamW(m.parameters(),lr=.001)
    before=score(m,ood,tok); m.train()
    for _ in range(steps):
        opt.zero_grad(); l=loss(m,rng.choices(tr,k=32),tok); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1); opt.step()
    out.mkdir(parents=True,exist_ok=False); fp=out/'model.safetensors'; q=out/'model-int8.safetensors'; n.export(m,fp); n.export(m,q,True)
    (out/'tokenizer.json').write_text(json.dumps(tok.pieces)); torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'rng':rng.getstate(),'steps':steps},out/'optimizer.pt')
    report=dict(parameters=sum(p.numel() for p in m.parameters()),steps=steps,train=len(tr),heldout=len(te),external=len(ood),vocabulary=m.emb.num_embeddings,external_before=before,heldout_scores=score(m,te,tok),external_scores=score(m,ood,tok),production_ready=False,files={p.name:n.sha(p.read_bytes()) for p in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--steps',type=int,default=400); a=p.parse_args(); train(a.out,a.steps)
