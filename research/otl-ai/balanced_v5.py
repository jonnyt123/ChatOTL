"""Resume v3 using its frozen tokenizer; expand training without exposing test prompts."""
import argparse,json,random
from pathlib import Path
import torch
from safetensors.torch import load_file
import experiment_v3 as e
import nano_v2 as n

def curriculum():
    train,test,ood=e.datasets(); excluded={r['prompt'] for r in test+ood}; seen={r['prompt'] for r in train}
    def add(task,p,a):
        if p not in seen and p not in excluded:
            train.append(dict(task=task,prompt=p,answer=a,source='OTL original v4 templates',license='CC0-1.0',authorized=True)); seen.add(p)
    # More varied arithmetic magnitudes and contextual extraction, never exact evaluation prompts.
    for a in range(20,80):
        for b in range(20): add('addition',f'{a}+{b}=',str(a+b))
    for c in ['red','blue','green','black','white','orange','purple','yellow','silver','gold','pink','brown']:
        for animal in ['cat','dog','bird','fish','horse','rabbit','bear','fox','owl','duck']:
            add('language',f'The {animal} is {c}. Color?',c)
            add('language',f'The {c} {animal} sleeps. Animal?',animal)
            add('extract',f'Color: {c}; Animal: {animal}. Animal?',animal)
    for a in range(100):
        add('parity',f'parity {a}:','odd' if a%2 else 'even')
        add('reverse',f'reverse {a+300}:',str(a+300)[::-1])
    # Fresh probes remain unseen in this and previous curricula.
    fresh=[dict(task='new-range',prompt=f'{a}+{a%17}=',answer=str(a+a%17)) for a in range(80,100)]
    fresh += [dict(task='new-template',prompt=f'A {animal} has {color} fur. Color?',answer=color) for animal in ['cat','fox','rabbit','bear'] for color in ['red','blue','green','silver']]
    assert not seen & {r['prompt'] for r in test+ood+fresh}
    return train,test,ood,fresh

def balanced_batch(rows, groups, rng, size=32):
    keys = sorted(groups)
    return rng.choices(rows, k=size//2) + [rng.choice(groups[rng.choice(keys)]) for _ in range(size-size//2)]

def run(source,out,target):
    torch.set_num_threads(1); torch.manual_seed(43); torch.use_deterministic_algorithms(True)
    meta=json.loads((source/'manifest.json').read_text()); tok=e.Tokenizer(json.loads((source/'tokenizer.json').read_text()))
    for name,digest in meta['files'].items():
        if n.sha((source/name).read_bytes())!=digest: raise ValueError('Checkpoint integrity failure')
    state=torch.load(source/'optimizer.pt',map_location='cpu',weights_only=True)
    start=state['steps']; train,test,ood,fresh=curriculum(); fingerprint=n.sha(json.dumps(train,sort_keys=True).encode())
    if target<=start or (state.get('dataset') and state['dataset']!=fingerprint): raise ValueError('Incompatible target or curriculum')
    m=e.Model(tok); m.load_state_dict(state['model']); opt=torch.optim.AdamW(m.parameters(),lr=.001); opt.load_state_dict(state['optimizer']); rng=random.Random(); rng.setstate(state['rng'])
    baseline={k:e.score(m,v,tok) for k,v in [('heldout',test),('legacy_ood',ood),('fresh_ood',fresh)]}
    from collections import defaultdict, Counter
    groups=defaultdict(list)
    for row in train: groups[row['task']].append(row)
    counts=Counter()
    out.mkdir(parents=True,exist_ok=False); m.train()
    for i in range(start,target):
        opt.zero_grad(); batch=balanced_batch(train,groups,rng); counts.update(r["task"] for r in batch); loss=e.loss(m,batch,tok); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1); opt.step()
        if (i+1)%100==0 or i+1==target:
            tmp=out/'optimizer.tmp'; torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),steps=i+1,dataset=fingerprint),tmp); tmp.replace(out/'optimizer.pt')
    (out/'tokenizer.json').write_text(json.dumps(tok.pieces)); n.export(m,out/'model.safetensors'); n.export(m,out/'model-int8.safetensors',True)
    scores={k:e.score(m,v,tok) for k,v in [('heldout',test),('legacy_ood',ood),('fresh_ood',fresh)]}
    report=dict(sampling='half natural / half uniform by task',sampled_by_task=dict(counts),parameters=sum(p.numel() for p in m.parameters()),steps=target,resumed_from=start,train=len(train),dataset_sha256=fingerprint,baseline=baseline,scores=scores,production_ready=False,files={p.name:n.sha(p.read_bytes()) for p in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--steps',type=int,required=True); a=p.parse_args(); run(a.source,a.out,a.steps)
