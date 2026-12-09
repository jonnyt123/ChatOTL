"""CPU-only retention-aware, confidence-gated teacher distillation experiment."""
import argparse, json, random
from pathlib import Path
import torch
from torch import nn
import retention_v8 as v8
import diverse_v7 as v7
import experiment_v3 as e
import nano_v2 as n
import compare_v6 as v6


def datasets():
    old,new,validation,history=v8.dataset()
    final=[]
    def add(task,p,a): final.append(dict(task=task,prompt=p,answer=str(a)))
    for i in range(12):
        a,b,c=310+i,3+i%11,2+i%5
        add('composite',f'Balance {a}, gain {b}, spend {c}. Balance?',a+b-c)
        add('subtraction',f'From {a} take off {b}. Result?',a-b)
        add('parity',f'Integer {a} has what parity?', 'odd' if a%2 else 'even')
        add('multiply',f'{i+32} parcels each hold {c}. Total?',(i+32)*c)
    for animal in ['cat','fox','duck']:
        for color in ['red','blue','green','silver']:
            add('extract',f'Creature: {animal}; coating: {color}. Which creature?',animal)
    # Historical evaluations are already exposed; use a fixed stratified subset for retention validation.
    groups=v7.groups(history['heldout']); retain=[]
    for task,rows in sorted(groups.items()): retain.extend(rows[:min(6,len(rows))])
    seen={r['prompt'] for r in old+new+validation+[r for rows in history.values() for r in rows]}
    assert len({r['prompt'] for r in final})==60 and not seen.intersection(r['prompt'] for r in final)
    return old,new,retain,validation,dict(history,final_v9=final)


def objective(student,teacher,y,weight):
    valid=y.ne(n.PAD)
    hard=nn.functional.cross_entropy(student.flatten(0,1),y.flatten(),ignore_index=n.PAD)
    # Never imitate a teacher's wrong top token. Ground truth remains the dominant loss.
    eligible=valid & teacher.argmax(-1).eq(y)
    if not weight or not eligible.any(): return hard,int(eligible.sum()),int(valid.sum())
    t=2.0
    soft=nn.functional.kl_div(nn.functional.log_softmax(student[eligible]/t,dim=-1),nn.functional.softmax(teacher[eligible]/t,dim=-1),reduction='batchmean')*t*t
    return hard+weight*soft,int(eligible.sum()),int(valid.sum())


def run(source,teacher_path,out,target,weight,resume=False):
    torch.set_num_threads(1); torch.manual_seed(91); torch.use_deterministic_algorithms(True)
    src,tok=v8.source_state(source); ts,tt=v8.source_state(teacher_path)
    if tok.pieces!=tt.pieces: raise ValueError('Teacher vocabulary differs')
    old,new,retain,val,history=datasets(); original=src['steps']; seed=91
    if not 0<=weight<=1 or target<=original: raise ValueError('Invalid training target')
    identity=dict(source=v6.digest(source/'optimizer.pt'),teacher=v6.digest(teacher_path/'optimizer.pt'),dataset=n.sha(json.dumps([old,new],sort_keys=True).encode()),validation=n.sha(json.dumps([retain,val],sort_keys=True).encode()),large=True,seed=seed,weight=weight,batch=16,length=64,lr=.0002,curriculum_steps=15)
    model=v7.model(tok,True); model.load_state_dict(src['model']); teacher=v7.model(tok,False);teacher.load_state_dict(ts['model']);teacher.eval()
    opt=torch.optim.AdamW(model.parameters(),lr=identity['lr']);opt.load_state_dict(src['optimizer'])
    for g in opt.param_groups:g['lr']=identity['lr']
    rng=random.Random(seed); start=original; records=[]; best=-1.; best_step=original; eligible=0; tokens=0
    if resume:
        s=torch.load(out/'optimizer.pt',weights_only=True,map_location='cpu')
        if s['identity']!=identity or not original<=s['steps']<=target: raise ValueError('Incompatible resume')
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);rng.setstate(s['rng']);torch.set_rng_state(s['torch_rng']);start=s['steps'];records=s['history'];best=s['best'];best_step=s['best_step'];eligible=s['eligible'];tokens=s['tokens']
    else: out.mkdir(parents=True,exist_ok=False)
    def save(step):
        return dict(identity=identity,steps=step,model=model.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),history=records,best=best,best_step=best_step,eligible=eligible,tokens=tokens)
    def assess(step):
        nonlocal best,best_step
        a=v8.total(e.score(model,retain,tok));b=v8.total(e.score(model,val,tok));metric=(a[0]/a[1]+b[0]/b[1])/2
        records.append(dict(step=step,retention=a,novel=b,metric=metric))
        if metric>best: best=metric;best_step=step;v6.save_atomic(save(step),out/'best.pt')
        v6.save_atomic(save(step),out/'optimizer.pt');model.train();print(records[-1],flush=True)
    if not resume: assess(start)
    og=v7.groups(old); easy=v7.groups([r for r in new if r['task']!='composite']);all_new=v7.groups(new)
    for step in range(start,target):
        rows=v7.pick(og,rng,8)+v7.pick(easy if step-original<15 else all_new,rng,8)
        x,y=v8.fixed_batch(rows,tok);opt.zero_grad()
        with torch.no_grad(): t=teacher(x)
        loss,a,b=objective(model(x),t,y,weight);eligible+=a;tokens+=b;loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if (step+1-original)%15==0 or step+1==target:assess(step+1)
        elif (step+1)%5==0:v6.save_atomic(save(step+1),out/'optimizer.pt')
    n.export(model,out/'last.safetensors');model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location='cpu')['model']);n.export(model,out/'model.safetensors');n.export(model,out/'model-int8.safetensors',True);(out/'tokenizer.json').write_text(json.dumps(tok.pieces))
    # Fixed benchmark: historical heldout, fresh OOD, prior and new final tests. No checkpoint selection uses these final prompts.
    bench={k:history[k] for k in ('heldout','fresh_ood','new_final','final_v9')}
    scores={fmt:{k:e.score(mod,rows,tok) for k,rows in bench.items()} for fmt,mod in [('fp32',v7.load_export(out/'model.safetensors',tok,True)),('int8',v7.load_export(out/'model-int8.safetensors',tok,True))]}
    report=dict(identity=identity,parameters=sum(p.numel() for p in model.parameters()),steps=target,selected_step=best_step,history=records,teacher_correct_tokens=eligible,supervised_tokens=tokens,scores=scores,production_ready=False,files={p.name:v6.digest(p) for p in out.iterdir() if p.name!='manifest.json'})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print({k:{n:v8.total(s) for n,s in v.items()} for k,v in scores.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--teacher',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--weight',type=float,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.source,a.teacher,a.out,a.steps,a.weight,a.resume)
