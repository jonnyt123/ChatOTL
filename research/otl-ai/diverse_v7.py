"""Offline template diversity, replay, and resumable training."""
import argparse, collections, json, random, time
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
import nano_v2 as n
import experiment_v3 as e
import balanced_v5 as v5
import compare_v6 as v6

def curriculum():
    replay,held,legacy,fresh=v5.curriculum(); novel=[]; unseen=[]
    ev=dict(heldout=held,legacy_ood=legacy,fresh_ood=fresh,previous_templates=v6.probes())
    def add(rows,task,p,a): rows.append(dict(task=task,prompt=p,answer=str(a),source='OTL original v7',license='CC0-1.0',authorized=True))
    for i in range(180):
        a=i+10;b=i%19+1;c=i%7+1
        for p in [f'Add {a} and {b}.',f'Sum: {a}, {b}.']:add(novel,'addition',p,a+b)
        for p in [f'Subtract {b} from {a}.',f'Difference: {a}, {b}.']:add(novel,'subtraction',p,a-b)
        for p in [f'Classify {a} as odd or even.',f'Parity of {a}?']:add(novel,'parity',p,'odd' if a%2 else 'even')
        add(novel,'composite',f'({a}+{b})-{c}=',a+b-c);add(novel,'composite',f'({a}-{b})+{c}=',a-b+c)
    for a in range(1,21):
        for b in range(1,11):
            add(novel,'multiply',f'Multiply {a} by {b}.',a*b);add(novel,'multiply',f'Product: {a}, {b}.',a*b)
    for color in ['red','blue','green','black','white','orange','purple','yellow','silver','gold','pink','brown']:
        for animal in ['cat','dog','bird','fish','horse','rabbit','bear','fox','owl','duck']:
            add(novel,'extract',f'{animal}: {color}. Find color.',color);add(novel,'extract',f'{color} {animal}. Find animal.',animal);add(novel,'extract',f'Color={color}; pet={animal}. Pet?',animal)
    for i in range(24):
        a=210+i;b=i%13+2;c=i%5+1
        add(unseen,'parity-unseen',f'Is {a} divisible by 2?','yes' if a%2==0 else 'no');add(unseen,'subtraction-unseen',f'Take {b} away from {a}:',a-b);add(unseen,'composite-unseen',f'Start {a}, add {b}, lose {c}.',a+b-c);add(unseen,'multiply-unseen',f'{21+i} groups of {c}:',(21+i)*c)
    for color in ['silver','blue','red','green']:
        for animal in ['owl','duck','cat','fox']:add(unseen,'extract-unseen',f'A {animal} looks {color}. Hue?',color)
    ev['new_families']=unseen;novel=list({r['prompt']:r for r in novel}.values())
    assert not {r['prompt'] for r in replay+novel}&{r['prompt'] for rows in ev.values() for r in rows}
    return replay,novel,ev
class Large(n.Model):
    def __init__(self,tok):
        super().__init__(width=256,layers=2,context=128);self.emb=nn.Embedding(259+len(tok.pieces),256);nn.init.normal_(self.emb.weight,std=.02);self.head=nn.Linear(256,self.emb.num_embeddings,bias=False);self.head.weight=self.emb.weight

def model(tok,large):return Large(tok) if large else e.Model(tok)
def load_export(path,tok,large):
    raw=load_file(str(path));m=model(tok,large);m.load_state_dict({k:v.float()*raw[k+'.scale'] if k+'.scale' in raw else v for k,v in raw.items() if not k.endswith('.scale')});return m.eval()
def groups(rows):
    g=collections.defaultdict(list)
    for row in rows:g[row['task']].append(row)
    return g
def pick(g,rng,k):
    keys=sorted(g);return [rng.choice(g[rng.choice(keys)]) for _ in range(k)]
def run(source,out,target,large=False,resume=False):
    torch.set_num_threads(1);torch.manual_seed(71);torch.use_deterministic_algorithms(True)
    meta=json.loads((source/'manifest.json').read_text())
    for name,sha in meta['files'].items():
        if v6.digest(source/name)!=sha:raise ValueError('Source integrity mismatch')
    tok=e.Tokenizer(json.loads((source/'tokenizer.json').read_text()));replay,novel,ev=curriculum();fingerprint=n.sha(json.dumps([replay,novel],sort_keys=True).encode());identity=dict(source=v6.digest(source/'optimizer.pt'),dataset=fingerprint,large=large,seed=71,lr=.0003 if not large else .001,batch=32)
    m=model(tok,large);opt=torch.optim.AdamW(m.parameters(),lr=identity['lr']);rng=random.Random(71);start=0
    if not large:
        src=torch.load(source/'optimizer.pt',map_location='cpu',weights_only=True);m.load_state_dict(src['model']);opt.load_state_dict(src['optimizer']);start=src['steps']
        for g in opt.param_groups:g['lr']=identity['lr']
    original=start;counts=collections.Counter();checkpoint=out/'optimizer.pt'
    if resume:
        s=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if s['identity']!=identity or not original<=s['steps']<=target:raise ValueError('Incompatible resume')
        m.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);rng.setstate(s['rng']);torch.set_rng_state(s['torch_rng']);start=s['steps'];counts.update(s['counts'])
    else:
        if target<=start:raise ValueError('Target must advance')
        out.mkdir(parents=True,exist_ok=False)
    old,new=groups(replay),groups(novel);m.train();t=time.monotonic()
    for step in range(start,target):
        rows=pick(old,rng,16)+pick(new,rng,16);counts.update(r['task'] for r in rows);opt.zero_grad();loss=e.loss(m,rows,tok);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if (step+1)%25==0 or step+1==target:v6.save_atomic(dict(identity=identity,steps=step+1,model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),counts=dict(counts)),checkpoint)
    elapsed=time.monotonic()-t;n.export(m,out/'model.safetensors');n.export(m,out/'model-int8.safetensors',True);(out/'tokenizer.json').write_text(json.dumps(tok.pieces))
    fp=load_export(out/'model.safetensors',tok,large);q=load_export(out/'model-int8.safetensors',tok,large)
    scores={k:{name:e.score(mod,rows,tok) for name,rows in ev.items()} for k,mod in [('fp32',fp),('int8_dequantized',q)]}
    report=dict(identity=identity,parameters=sum(p.numel() for p in m.parameters()),steps=target,resumed_from=start,replay_examples=len(replay),new_examples=len(novel),counts=dict(counts),seconds=elapsed,scores=scores,production_ready=False,files={p.name:v6.digest(p) for p in out.iterdir() if p.name!='manifest.json'});(out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--large',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.source,a.out,a.steps,a.large,a.resume)
