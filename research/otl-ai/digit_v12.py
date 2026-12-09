"""Offline learned digit primitive experiment. Not a production model/router."""
import argparse, hashlib, json, os, random
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import save_file, load_file

SEED = 127
BATCH = 64


def dataset():
    # Keep both operand orders together; hold out entire unordered pairs for every operation.
    pairs = [(a,b) for a in range(10) for b in range(a,10)]
    random.Random(SEED).shuffle(pairs)
    splits = []
    for group in (pairs[:43], pairs[43:49], pairs[49:]):
        rows = []
        for a,b in group:
            for x,y in sorted({(a,b),(b,a)}):
                for op in (0,1,2):
                    for carry in ((0,1) if op != 2 else (0,)):
                        z = x+y+carry if op==0 else x-y-carry if op==1 else x*y
                        digit = z%10
                        high = int(z<0) if op==1 else z//10
                        rows.append((x,y,carry,op,high*10+digit))
        splits.append(rows)
    return splits


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(6,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.joint = nn.Linear(64,100)
        self.ones = nn.Linear(64,10)
        self.high = nn.Linear(64,10)
    def forward(self,x):
        features = torch.cat([x[:,:2].float()/9,x[:,2:3].float(),nn.functional.one_hot(x[:,3],3).float()],1)
        hidden=self.body(features)
        return self.joint(hidden),self.ones(hidden),self.high(hidden)


def tensors(rows):
    t=torch.tensor(rows,dtype=torch.long)
    return t[:,:4],t[:,4]


@torch.no_grad()
def evaluate(model,rows):
    model.eval(); x,y=tensors(rows); prediction=model(x)[0].argmax(-1)
    return {name:[int((prediction[mask]==y[mask]).sum()),int(mask.sum())] for op,name in enumerate(('add','subtract','multiply')) if (mask:=x[:,3].eq(op)).any()}


def atomic(state,path):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(state,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def load_export(path):
    raw=load_file(str(path)); model=DigitNet(); model.load_state_dict({k:v.float()*raw[k+'.scale'] if k+'.scale' in raw else v for k,v in raw.items() if not k.endswith('.scale')}); return model.eval()


def export(model,path,quantized=False):
    weights={}
    for k,v in model.state_dict().items():
        if quantized:
            scale=v.abs().max().clamp_min(1e-8)/127
            weights[k]=(v/scale).round().clamp(-127,127).to(torch.int8);weights[k+'.scale']=scale.reshape(1)
        else: weights[k]=v.contiguous()
    save_file(weights,str(path))


def total(scores):return [sum(v[0] for v in scores.values()),sum(v[1] for v in scores.values())]


def run(out,mode,target,resume=False,write_exports=True):
    torch.set_num_threads(1);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
    if mode not in ('joint','auxiliary') or target<=0:raise ValueError('invalid experiment')
    train,val,test=dataset(); identity=dict(mode=mode,seed=SEED,batch=BATCH,lr=.003,dataset=hashlib.sha256(json.dumps([train,val,test]).encode()).hexdigest())
    model=DigitNet();opt=torch.optim.AdamW(model.parameters(),lr=identity['lr']);rng=random.Random(SEED);start=0;history=[];best=-1;selected=0
    if resume:
        state=torch.load(out/'optimizer.pt',weights_only=True,map_location='cpu')
        if state['identity']!=identity or state['step']>target:raise ValueError('incompatible resume')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);rng.setstate(state['rng']);torch.set_rng_state(state['torch_rng']);start=state['step'];history=state['history'];best=state['best'];selected=state['selected']
    else:out.mkdir(parents=True,exist_ok=False)
    def save(step):return dict(identity=identity,step=step,model=model.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),history=history,best=best,selected=selected)
    def assess(step):
        nonlocal best,selected
        result=evaluate(model,val);correct,den=total(result);history.append(dict(step=step,validation=result,correct=correct,total=den))
        if correct>best:best=correct;selected=step;atomic(save(step),out/'best.pt')
        atomic(save(step),out/'optimizer.pt');model.train()
    if not resume:assess(0)
    for step in range(start,target):
        x,y=tensors(rng.choices(train,k=BATCH));joint,ones,high=model(x);loss=nn.functional.cross_entropy(joint,y)
        if mode=='auxiliary':loss=loss+.5*(nn.functional.cross_entropy(ones,y%10)+nn.functional.cross_entropy(high,y//10))
        opt.zero_grad();loss.backward();opt.step()
        if (step+1)%100==0:assess(step+1)
        elif (step+1)%20==0 or step+1==target:atomic(save(step+1),out/'optimizer.pt')
    if not write_exports:return model
    export(model,out/'last.safetensors');model.load_state_dict(torch.load(out/'best.pt',weights_only=True)['model']);export(model,out/'model.safetensors');export(model,out/'model-int8.safetensors',True)
    scores={name:{'train':evaluate(m,train),'validation':evaluate(m,val),'test':evaluate(m,test)} for name,m in [('fp32',load_export(out/'model.safetensors')),('int8_dequantized',load_export(out/'model-int8.safetensors'))]}
    report=dict(identity=identity,parameters=sum(p.numel() for p in model.parameters()),steps=target,selected_step=selected,split_sizes=list(map(len,(train,val,test))),history=history,scores=scores,production_ready=False,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.name!='manifest.json'})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(mode,selected,{k:{s:total(v) for s,v in x.items()} for k,x in scores.items()},flush=True);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['joint','auxiliary'],required=True);p.add_argument('--steps',type=int,default=600);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.out,a.mode,a.steps,a.resume)
