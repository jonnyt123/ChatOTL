"""Offline continuation with fixed-compute replay comparison and validation-only selection."""
import argparse, collections, json, random, time
from pathlib import Path
import torch
from torch import nn
import diverse_v7 as v7
import experiment_v3 as e
import nano_v2 as n
import compare_v6 as v6


def dataset():
    old, novel, evaluation = v7.curriculum()
    new, validation, final = [], [], []
    def add(rows, task, prompt, answer):
        rows.append(dict(task=task, prompt=prompt, answer=str(answer), source='OTL original v8', license='CC0-1.0', authorized=True))
    for i in range(160):
        a, b, c = 5+i, 1+i%17, 1+i%9
        add(new, 'composite', f'Compute {a}+{b}-{c}.', a+b-c)
        add(new, 'composite', f'Compute {a}-{b}+{c}.', a-b+c)
        add(new, 'parity', f'Number {a}: odd or even?', 'odd' if a%2 else 'even')
        add(new, 'subtraction', f'Remove {b} from {a}.', a-b)
        add(new, 'multiply', f'Calculate {1+i%19} x {c}.', (1+i%19)*c)
    for color in ['red','blue','green','black','white','orange','purple','yellow','silver','gold','pink','brown']:
        for animal in ['cat','dog','bird','fish','horse','rabbit','bear','fox','owl','duck']:
            add(new, 'extract', f'Pet {animal}, shade {color}. Shade?', color)
            add(new, 'extract', f'Pet {animal}, shade {color}. Pet?', animal)
    for i in range(12):
        a,b,c=180+i,2+i%9,1+i%5
        add(validation,'composite-val',f'Begin {a}; plus {b}; minus {c}.',a+b-c)
        add(validation,'parity-val',f'Parity check for {a}:', 'odd' if a%2 else 'even')
        add(validation,'subtraction-val',f'Deduct {b} from {a}:',a-b)
        add(validation,'multiply-val',f'Find {i+3} multiplied by {c}:',(i+3)*c)
        add(final,'composite-test',f'{a+50} increased by {b}, then decreased by {c}?',a+50+b-c)
        add(final,'parity-test',f'Odd/even classification: {a+50}', 'odd' if (a+50)%2 else 'even')
        add(final,'subtraction-test',f'What remains of {a+50} after removing {b}?',a+50-b)
        add(final,'multiply-test',f'Total in {i+23} sets of {c}?',(i+23)*c)
    for color in ['red','blue','green','silver']:
        for animal in ['cat','fox','duck']:
            add(validation,'extract-val',f'Animal={animal}, tint={color}. Tint?',color)
            add(final,'extract-test',f'A {color} {animal} arrived. Name the creature.',animal)
    new=list({r['prompt']:r for r in new}.values())
    training=old+novel+new
    assert len({r['prompt'] for r in training})==len(training)
    sets=[{r['prompt'] for r in training},{r['prompt'] for r in validation},{r['prompt'] for r in final},{r['prompt'] for rows in evaluation.values() for r in rows}]
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    return old, novel+new, validation, dict(evaluation, new_final=final)


def total(stats):
    return [sum(v[0] for v in stats.values()),sum(v[1] for v in stats.values())]


def fixed_batch(rows,tok):
    x,y=e.batch(rows,tok)
    if x.shape[1]>64: raise ValueError('Sequence exceeds fixed training width')
    return tuple(nn.functional.pad(t,(0,64-t.shape[1]),value=n.PAD) for t in (x,y))


def source_state(source):
    meta=json.loads((source/'manifest.json').read_text())
    for name,sha in meta['files'].items():
        if v6.digest(source/name)!=sha: raise ValueError('Source hash mismatch')
    return torch.load(source/'optimizer.pt',map_location='cpu',weights_only=True), e.Tokenizer(json.loads((source/'tokenizer.json').read_text()))


def run(source,out,steps,replay,seed=83,resume=False):
    torch.set_num_threads(1); torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    src,tok=source_state(source); large=src['identity']['large']; original=src['steps']
    old,new,val,ev=dataset(); g,h=v7.groups(old),v7.groups(new)
    identity=dict(source=v6.digest(source/'optimizer.pt'),dataset=n.sha(json.dumps([old,new],sort_keys=True).encode()),validation=n.sha(json.dumps(val,sort_keys=True).encode()),large=large,replay=replay,batch=32,length=64,seed=seed,lr=.0003)
    if not 0<=replay<=32 or steps<=original: raise ValueError('Invalid training target or replay count')
    m=v7.model(tok,large); m.load_state_dict(src['model']); opt=torch.optim.AdamW(m.parameters(),lr=identity['lr']); opt.load_state_dict(src['optimizer'])
    for group in opt.param_groups: group['lr']=identity['lr']
    rng=random.Random(seed); start=original; history=[]; counts=collections.Counter(); best=-1; best_step=original
    if resume:
        state=torch.load(out/'optimizer.pt',map_location='cpu',weights_only=True)
        if state['identity']!=identity or not original<=state['steps']<=steps: raise ValueError('Incompatible resume')
        m.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);rng.setstate(state['rng']);torch.set_rng_state(state['torch_rng']);start=state['steps'];history=state['history'];counts.update(state['counts']);best=state['best'];best_step=state['best_step']
    else: out.mkdir(parents=True,exist_ok=False)
    def save(step):
        return dict(identity=identity,steps=step,model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),counts=dict(counts),history=history,best=best,best_step=best_step)
    def assess(step):
        nonlocal best,best_step
        scores=e.score(m,val,tok); correct,den=total(scores); history.append(dict(step=step,correct=correct,total=den,by_task=scores))
        if correct>best:
            best,best_step=correct,step;v6.save_atomic(save(step),out/'best.pt')
        v6.save_atomic(save(step),out/'optimizer.pt');m.train()
    if not resume: assess(start)
    t=time.monotonic()
    for step in range(start,steps):
        rows=v7.pick(g,rng,replay)+v7.pick(h,rng,32-replay);counts.update(r['task'] for r in rows)
        x,y=fixed_batch(rows,tok);opt.zero_grad();loss=nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=n.PAD);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if (step+1)%50==0 or step+1==steps: assess(step+1)
        elif (step+1)%10==0: v6.save_atomic(save(step+1),out/'optimizer.pt')
    elapsed=time.monotonic()-t
    n.export(m,out/'last.safetensors');m.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True)['model']);n.export(m,out/'model.safetensors');n.export(m,out/'model-int8.safetensors',True);(out/'tokenizer.json').write_text(json.dumps(tok.pieces))
    scores={fmt:{k:e.score(mod,rows,tok) for k,rows in ev.items()} for fmt,mod in [('fp32',v7.load_export(out/'model.safetensors',tok,large)),('int8',v7.load_export(out/'model-int8.safetensors',tok,large))]}
    report=dict(identity=identity,parameters=sum(p.numel() for p in m.parameters()),steps=steps,selected_step=best_step,history=history,seconds=elapsed,old_examples=len(old),new_examples=len(new),scores=scores,production_ready=False,files={p.name:v6.digest(p) for p in out.iterdir() if p.name!='manifest.json'})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='scores'}),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--replay',type=int,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.source,a.out,a.steps,a.replay,resume=a.resume)
