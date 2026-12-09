"""Offline equal-shape continuation experiment; no production integration."""
import argparse, collections, hashlib, json, random, os, time
from pathlib import Path
import torch
import nano_v2 as n
import experiment_v3 as e
import balanced_v5 as v5
BATCH, LENGTH, LR = 32, 32, 0.0003

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def probes():
    rows=[]
    def add(task,p,a): rows.append(dict(task=task,prompt=p,answer=a))
    for x in range(101,117): add('parity-new',f'Even or odd: {x}?','odd' if x%2 else 'even')
    for x in range(120,136): add('subtract-new',f'{x} minus {x%23}?',str(x-x%23))
    for x in range(20,32): add('multiply-new',f'{x} times 3?',str(x*3))
    for color in ['red','green','silver','blue']: add('extract-new',f'Fox wears {color}. What color?',color)
    return rows

def setup(source):
    meta=json.loads((source/'manifest.json').read_text())
    for name,sha in meta['files'].items():
        if digest(source/name)!=sha: raise ValueError('Source hash mismatch: '+name)
    state=torch.load(source/'optimizer.pt',map_location='cpu',weights_only=True)
    tok=e.Tokenizer(json.loads((source/'tokenizer.json').read_text()))
    train,held,legacy,fresh=v5.curriculum()
    evaluation=dict(heldout=held,legacy_ood=legacy,fresh_ood=fresh,unseen_templates=probes())
    train_prompts={r['prompt'] for r in train}
    assert all(not train_prompts.intersection(r['prompt'] for r in rows) for rows in [held,fresh,evaluation['unseen_templates']])
    fingerprint=n.sha(json.dumps(train,sort_keys=True).encode())
    if state['dataset']!=fingerprint: raise ValueError('Dataset changed')
    return state,tok,train,evaluation,fingerprint

def sample(rows,groups,rng,mode):
    if mode=='uniform': return rng.choices(rows,k=BATCH)
    if mode!='balanced': raise ValueError('Unknown sampling mode')
    keys=sorted(groups)
    return rng.choices(rows,k=16)+[rng.choice(groups[rng.choice(keys)]) for _ in range(16)]

def fixed_batch(rows,tok):
    x,y=e.batch(rows,tok)
    if x.shape[1]>LENGTH: raise ValueError('Training sequence too long')
    return torch.nn.functional.pad(x,(0,LENGTH-x.shape[1]),value=n.PAD),torch.nn.functional.pad(y,(0,LENGTH-y.shape[1]),value=n.PAD)

def save_atomic(state,path):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(state,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def run(source,out,mode,target,resume=False,evaluate=True):
    torch.set_num_threads(1); torch.manual_seed(43); torch.use_deterministic_algorithms(True)
    state,tok,rows,evals,fingerprint=setup(source)
    identity=dict(source=digest(source/'optimizer.pt'),dataset=fingerprint,mode=mode,batch=BATCH,length=LENGTH,lr=LR)
    start=state['steps']; original=start; rng=random.Random(839); counts=collections.Counter()
    m=e.Model(tok); m.load_state_dict(state['model']); opt=torch.optim.AdamW(m.parameters(),lr=LR); opt.load_state_dict(state['optimizer'])
    for g in opt.param_groups:g['lr']=LR
    checkpoint=out/'optimizer.pt'
    if resume:
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['identity']!=identity or not original<=saved['steps']<=target: raise ValueError('Incompatible resume')
        m.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); rng.setstate(saved['rng']); torch.set_rng_state(saved['torch_rng']); counts.update(saved['counts']); start=saved['steps']
    else:
        if target<=start: raise ValueError('Target must advance')
        out.mkdir(parents=True,exist_ok=False)
    groups=collections.defaultdict(list)
    for row in rows: groups[row['task']].append(row)
    m.train(); started=time.monotonic()
    for step in range(start,target):
        batch=sample(rows,groups,rng,mode); counts.update(r['task'] for r in batch)
        x,y=fixed_batch(batch,tok); opt.zero_grad(); loss=torch.nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=n.PAD); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1); opt.step()
        if (step+1)%10==0 or step+1==target:
            save_atomic(dict(identity=identity,dataset=fingerprint,steps=step+1,model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),counts=dict(counts)),checkpoint)
    elapsed=time.monotonic()-started
    if evaluate:
        n.export(m,out/'model.safetensors'); n.export(m,out/'model-int8.safetensors',True); (out/'tokenizer.json').write_text(json.dumps(tok.pieces))
        scores={k:e.score(m,v,tok) for k,v in evals.items()}
        report=dict(identity=identity,steps=target,resumed_from=start,original=original,parameters=sum(p.numel() for p in m.parameters()),counts=dict(counts),seconds=elapsed,scores=scores,production_ready=False,files={p.name:digest(p) for p in out.iterdir() if p.name!='manifest.json'})
        (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report),flush=True)
    return m

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['uniform','balanced'],required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--no-eval',action='store_true');a=p.parse_args();run(a.source,a.out,a.mode,a.steps,a.resume,not a.no_eval)
