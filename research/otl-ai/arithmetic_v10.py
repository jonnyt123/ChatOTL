"""Paired CPU arithmetic experiment with mixed digit-separated inputs and replay."""
import argparse,json,random,re
from pathlib import Path
import torch
from torch import nn
import distill_v9 as v9
import retention_v8 as v8
import diverse_v7 as v7
import experiment_v3 as e
import nano_v2 as n
import compare_v6 as v6
BATCH,WIDTH,SEED,LR=16,64,109,.0003

def digits(p):return re.sub(r'\d+',lambda m:' '.join(m.group()),p)
def transformed(r):return dict(r,prompt=digits(r['prompt']))
def dataset():
    old,new,retain,val,hist=v9.datasets();train=[];valid=[];final=[]
    def add(rows,task,p,a):rows.append(dict(task=task,prompt=p,answer=str(a),source='OTL original v10',license='CC0-1.0',authorized=True))
    for a in range(10,90):
        for b in (1+a%9,10+(a*7)%29):
            c=1+a%9
            for task,expr,ans in [('subtract',f'{a} - {b}',a-b),('multiply',f'{a} * {b}',a*b),('composite',f'{a} + {b} - {c}',a+b-c),('add',f'{a} + {b}',a+b)]:add(train,task,f'Calculate {expr}:',ans)
    for a in range(100,112):
        b=11+a%17;c=1+a%9;x=a+40
        for task,p,q,ans,ans2 in [('subtract',f'{a} - {b}',f'{x} minus {b}',a-b,x-b),('multiply',f'{a} * {c}',f'{x} times {c}',a*c,x*c),('composite',f'{a} + {b} - {c}',f'{x} plus {b} minus {c}',a+b-c,x+b-c),('add',f'{a} + {b}',f'{x} plus {b}',a+b,x+b)]:
            add(valid,task,f'Solve {p}.',ans);add(final,task,f'Result of {q}?',ans2)
    for color in ('red','blue','silver','green'):
        for animal in ('cat','fox','duck'):
            add(valid,'extract',f'Identify hue: {color} {animal}.',color);add(final,'extract',f'Identify animal: {color} {animal}.',animal)
    prior={r['prompt'] for r in old+new+retain+val+[r for rows in hist.values() for r in rows]}
    sets=[{r['prompt'] for r in rows} for rows in (train,valid,final)]
    assert all(len(s)==len(rows) for s,rows in zip(sets,(train,valid,final)))
    assert all(not s&prior for s in sets) and all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    return old+new,train,retain,valid,final,hist

@torch.no_grad()
def score(m,rows,tok):
    m.eval();groups={};stats={}
    for r in rows:
        ids=[n.BOS]+tok.encode(r['prompt']);groups.setdefault(len(ids),[]).append((r,ids))
    for length,group in groups.items():
        for start in range(0,len(group),16):
            items=group[start:start+16];x=torch.tensor([ids for _,ids in items]);done=torch.zeros(len(items),dtype=torch.bool);outputs=[[] for _ in items]
            for _ in range(min(32,m.context-length)):
                logits=m(x)[:,-1].clone();logits[:,n.PAD:n.BOS+1]=-float('inf');nxt=logits.argmax(-1)
                for i,t in enumerate(nxt.tolist()):
                    if not done[i] and t!=n.EOS:outputs[i].append(t)
                done|=nxt.eq(n.EOS)
                if done.all():break
                x=torch.cat([x,nxt[:,None]],dim=1)
            for (r,_),output in zip(items,outputs):
                s=stats.setdefault(r['task'],[0,0]);s[0]+=int(tok.decode(output)==r['answer']);s[1]+=1
    return stats

def run(source,out,target,mode,resume=False,export=True):
    torch.set_num_threads(2);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
    src,tok=v8.source_state(source);initial=src['steps'];replay,train,retain,valid,final,hist=dataset()
    if target<=initial or mode not in ('raw','mixed'):raise ValueError('Invalid run')
    identity=dict(source=v6.digest(source/'optimizer.pt'),dataset=n.sha(json.dumps([replay,train,retain,valid],sort_keys=True).encode()),large=True,seed=SEED,mode=mode,batch=BATCH,length=WIDTH,lr=LR)
    m=v7.model(tok,True);m.load_state_dict(src['model']);opt=torch.optim.AdamW(m.parameters(),lr=LR);opt.load_state_dict(src['optimizer'])
    for g in opt.param_groups:g['lr']=LR
    rng=random.Random(SEED);start=initial;records=[];best=-1;best_step=initial
    if resume:
        s=torch.load(out/'optimizer.pt',weights_only=True,map_location='cpu')
        if s['identity']!=identity or not initial<=s['steps']<=target:raise ValueError('Incompatible resume')
        m.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);rng.setstate(s['rng']);torch.set_rng_state(s['torch_rng']);start=s['steps'];records=s['history'];best=s['best'];best_step=s['best_step']
    else:out.mkdir(parents=True,exist_ok=False)
    def save(step):return dict(identity=identity,steps=step,model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),history=records,best=best,best_step=best_step)
    def assess(step):
        nonlocal best,best_step
        a=v8.total(score(m,retain,tok));b=v8.total(score(m,valid,tok));c=v8.total(score(m,[transformed(r) for r in valid],tok));metric=.5*a[0]/a[1]+.25*b[0]/b[1]+.25*c[0]/c[1]
        result=dict(step=step,retention=a,raw=b,digits=c,metric=metric);records.append(result)
        if metric>best:best=metric;best_step=step;v6.save_atomic(save(step),out/'best.pt')
        v6.save_atomic(save(step),out/'optimizer.pt');m.train();print(result,flush=True)
    if not resume:assess(start)
    old=v7.groups(replay);easy=v7.groups([r for r in train if r['task'] in ('add','subtract')]);hard=v7.groups(train)
    for step in range(start,target):
        novel=v7.pick(easy if step-initial<30 else hard,rng,8)
        rows=v7.pick(old,rng,8)+[transformed(r) if mode=='mixed' and (step+i)%2==0 else r for i,r in enumerate(novel)]
        x,y=v8.fixed_batch(rows,tok);opt.zero_grad();loss=nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=n.PAD);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if (step+1-initial)%30==0 or step+1==target:assess(step+1)
        elif (step+1)%10==0:v6.save_atomic(save(step+1),out/'optimizer.pt')
    if not export:return m
    n.export(m,out/'last.safetensors');m.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location='cpu')['model']);n.export(m,out/'model.safetensors');n.export(m,out/'model-int8.safetensors',True);(out/'tokenizer.json').write_text(json.dumps(tok.pieces))
    bench={k:hist[k] for k in ('heldout','fresh_ood','final_v9')};bench.update(raw_final=final,digit_final=[transformed(r) for r in final]);scores={fmt:{k:score(mod,rows,tok) for k,rows in bench.items()} for fmt,mod in [('fp32',v7.load_export(out/'model.safetensors',tok,True)),('int8',v7.load_export(out/'model-int8.safetensors',tok,True))]}
    report=dict(identity=identity,parameters=sum(p.numel() for p in m.parameters()),steps=target,selected_step=best_step,history=records,training_examples=len(replay)+len(train),new_examples=len(train),scores=scores,production_ready=False,files={p.name:v6.digest(p) for p in out.iterdir() if p.name!='manifest.json'})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print({k:{n:v8.total(s) for n,s in v.items()} for k,v in scores.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--mode',choices=['raw','mixed'],required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.source,a.out,a.steps,a.mode,a.resume)
