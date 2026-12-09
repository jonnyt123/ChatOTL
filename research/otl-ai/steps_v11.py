"""Controlled auxiliary arithmetic supervision with a mastery gate."""
import argparse,json,random
from pathlib import Path
import torch
from torch import nn
import arithmetic_v10 as v
v8,v7,v6,e,n=v.v8,v.v7,v.v6,v.e,v.n
SEED=113

def calc(a,b,op):return a+b if op=='+' else a-b if op=='-' else a*b

def columns(a,b,op):
    if op not in ('+','-') or min(a,b)<0 or (op=='-' and a<b):raise ValueError('Invalid operands')
    carry=0;result=[]
    for _ in range(max(len(str(a)),len(str(b)))):
        z=a%10+b%10+carry if op=='+' else a%10-b%10-carry
        carry=int(z>=10) if op=='+' else int(z<0)
        result.append((z%10,carry));a//=10;b//=10
    return result

def dataset():
    old,new,retain,_,_,_=v.dataset();replay=old+new;stages=[[],[],[]];mastery=[];final=[]
    def row(t,p,a):return dict(task=t,prompt=p,answer=str(a))
    def pair(a,b,op):
        direct=row(op,f'Compute exactly: {a}{op}{b}=',calc(a,b,op))
        if op=='*':aux=row('partial',f'Units product {a%10}*{b%10}=',(a%10)*(b%10))
        else:
            d,c=columns(a,b,op)[0];term='carry' if op=='+' else 'borrow'
            aux=row(term,f'Units {a%10}{op}{b%10}: digit,{term}?',f'{d},{c}')
        return direct,aux
    for a in range(10):
        for b in range(10):
            for op in '+-*':
                if op=='-' and a<b:continue
                if (a*11+b*7)%5==0:mastery.append(row('single'+op,f'One-digit {a} {op} {b}:',calc(a,b,op)))
                else:stages[0].append(pair(a,b,op))
    for a in range(11,70):
        b=1+a%9;c=10+a%7
        for op in '+-*':stages[1].append(pair(a,b,op))
        for op in '+-':
            if op=='-' and a<c:continue
            stages[2].append(pair(a,c,op))
        stages[2].append((row('composite',f'Compute exactly: {a}+{b}-{c}=',a+b-c),row('partial',f'First sum {a}+{b}=',a+b)))
    for i in range(10):
        a=150+i;b=1+i%9;c=2+i%5
        for op in '+-*':final.append(row('multi'+op,f'Give the value: {a} {op} {b}.',calc(a,b,op)))
        final.append(row('composite',f'Value after {a}+{b}-{c}?',a+b-c))
    for a,b in [(2,9),(8,7),(3,5),(9,9),(4,6),(1,3)]:
        d,c=columns(a,b,'+')[0];final.append(row('carry',f'Ones {a}+{b}: digit and carry.',f'{d},{c}'))
        d,c=columns(a+10,b,'-')[0];final.append(row('borrow',f'Ones {a+10}-{b}: digit and borrow.',f'{d},{c}'))
    for color,animal in [('red','cat'),('blue','fox'),('green','duck'),('silver','owl')]:final.append(row('extract',f'Name animal in {color} {animal}.',animal))
    train={r['prompt'] for r in replay+[r for s in stages for p in s for r in p]};a={r['prompt'] for r in mastery};b={r['prompt'] for r in final}
    assert not train&a and not train&b and not a&b
    return replay,stages,retain,mastery,final

def run(source,out,target,mode,resume=False,export=True):
    torch.set_num_threads(2);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
    src,tok=v8.source_state(source);initial=src['steps'];replay,stages,retain,mastery,final=dataset()
    if target<=initial or mode not in ('direct','intermediate'):raise ValueError('Invalid experiment')
    identity=dict(source=v6.digest(source/'optimizer.pt'),dataset=n.sha(json.dumps([replay,stages,retain,mastery],sort_keys=True).encode()),large=True,mode=mode,seed=SEED,batch=16,length=64,lr=.0004,threshold=.8)
    m=v7.model(tok,True);m.load_state_dict(src['model']);opt=torch.optim.AdamW(m.parameters(),lr=identity['lr']);opt.load_state_dict(src['optimizer'])
    for g in opt.param_groups:g['lr']=identity['lr']
    rng=random.Random(SEED);start=initial;history=[];best=-1;selected=initial;stage=0
    if resume:
        s=torch.load(out/'optimizer.pt',weights_only=True,map_location='cpu')
        if s['identity']!=identity or not initial<=s['steps']<=target:raise ValueError('Incompatible resume')
        m.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);rng.setstate(s['rng']);torch.set_rng_state(s['torch_rng']);start=s['steps'];history=s['history'];best=s['best'];selected=s['selected'];stage=s['stage']
    else:out.mkdir(parents=True,exist_ok=False)
    def save(step):return dict(identity=identity,steps=step,model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),history=history,best=best,selected=selected,stage=stage)
    def assess(step):
        nonlocal best,selected,stage
        a=v8.total(v.score(m,retain,tok));b=v8.total(v.score(m,mastery,tok));metric=(a[0]/a[1]+b[0]/b[1])/2
        if b[0]/b[1]>=identity['threshold']:stage=min(2,stage+1)
        item=dict(step=step,retention=a,mastery=b,metric=metric,stage=stage);history.append(item)
        if metric>best:best=metric;selected=step;v6.save_atomic(save(step),out/'best.pt')
        v6.save_atomic(save(step),out/'optimizer.pt');m.train();print(item,flush=True)
    if not resume:assess(initial)
    old=v7.groups(replay)
    for step in range(start,target):
        chosen=rng.choices([p for s in stages[:stage+1] for p in s],k=8)
        rows=v7.pick(old,rng,8)+[p[int(mode=='intermediate' and i%2==1)] for i,p in enumerate(chosen)]
        x,y=v8.fixed_batch(rows,tok);opt.zero_grad();loss=nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=n.PAD);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if (step+1-initial)%20==0:assess(step+1)
        elif (step+1-initial)%10==0 or step+1==target:v6.save_atomic(save(step+1),out/'optimizer.pt')
    if not export:return m
    n.export(m,out/'last.safetensors');m.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location='cpu')['model']);n.export(m,out/'model.safetensors');n.export(m,out/'model-int8.safetensors',True);(out/'tokenizer.json').write_text(json.dumps(tok.pieces))
    bench=dict(mastery=mastery,final=final,retention=retain);scores={fmt:{k:v.score(mod,r,tok) for k,r in bench.items()} for fmt,mod in [('fp32',v7.load_export(out/'model.safetensors',tok,True)),('int8',v7.load_export(out/'model-int8.safetensors',tok,True))]}
    report=dict(identity=identity,parameters=sum(p.numel() for p in m.parameters()),steps=target,selected_step=selected,history=history,scores=scores,production_ready=False,files={p.name:v6.digest(p) for p in out.iterdir() if p.name!='manifest.json'})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print({k:{n:v8.total(s) for n,s in v.items()} for k,v in scores.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--mode',choices=['direct','intermediate'],required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.source,a.out,a.steps,a.mode,a.resume)
