"""Operator-conditioned learned scalar regression; explicit polynomial inductive bias."""
import argparse, hashlib, json, random
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import save_file, load_file
import digit_v12 as v

SEED=137

class ScalarNet(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ('linear','bilinear'): raise ValueError('unknown mode')
        self.mode=mode
        self.weights=nn.Parameter(torch.zeros(3, 5 if mode=='bilinear' else 4))
    def forward(self,x):
        a,b,c=x[:,:3].float().unbind(1)
        features=[torch.ones_like(a),a/9,b/9,c]
        if self.mode=='bilinear': features.append(a*b/81)
        return (torch.stack(features,1)*self.weights[x[:,3]]).sum(1)*100

def values(rows):
    x,y=v.tensors(rows)
    return x,torch.where(x[:,3]==1,y%10-10*(y//10),y).float()

@torch.no_grad()
def score(m,rows):
    x,y=values(rows); p=m(x).round()
    return {name:[int((p[mask]==y[mask]).sum()),int(mask.sum())] for op,name in enumerate(('add','subtract','multiply')) if (mask:=x[:,3]==op).any()}

@torch.no_grad()
def primitive(m,a,b,c,op):
    return int(m(torch.tensor([[a,b,c,op]])).round().item())

def compose(m,a,b,op):
    # Deterministic column orchestration, only digit results are learned.
    if min(a,b)<0 or (op==1 and a<b): raise ValueError('unsupported operands')
    if op==2:
        total=0
        for i,x in enumerate(reversed(str(a))):
            for j,y in enumerate(reversed(str(b))):
                z=primitive(m,int(x),int(y),0,2)
                if not 0<=z<=81: return None
                total+=z*10**(i+j)
        return total
    carry=0; total=0; place=1
    while a or b:
        z=primitive(m,a%10,b%10,carry,op)
        if not (-10<=z<=9 if op==1 else 0<=z<=19): return None
        total+=(z%10)*place; carry=int(z<0) if op==1 else z//10
        a//=10;b//=10;place*=10
    if op==1: return None if carry else total
    return total+carry*place

def composed_score(m):
    rng=random.Random(819); result={}
    for op,name in enumerate(('add','subtract','multiply')):
        correct=0
        for _ in range(100):
            a,b=rng.randint(100,999),rng.randint(100,999)
            if op==1: a,b=max(a,b),min(a,b)
            expected=(a+b,a-b,a*b)[op]
            correct+=compose(m,a,b,op)==expected
        result[name]=[correct,100]
    return result

def load(path,mode):
    m=ScalarNet(mode); raw=load_file(str(path)); m.load_state_dict({'weights':raw['weights'].float()*raw.get('scale',torch.tensor(1.))});return m.eval()

def export(m,path,quant=False):
    w=m.weights.detach().contiguous()
    if quant:
        scale=w.abs().amax(1,keepdim=True).clamp_min(1e-8)/127
        save_file({'weights':(w/scale).round().clamp(-127,127).to(torch.int8),'scale':scale},str(path))
    else:save_file({'weights':w},str(path))

def run(out,mode,target,resume=False,write=True):
    torch.set_num_threads(1);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
    train,val,test=v.dataset(); x,y=values(train); identity=dict(mode=mode,seed=SEED,dataset=hashlib.sha256(json.dumps([train,val,test]).encode()).hexdigest(),lr=.03)
    m=ScalarNet(mode); opt=torch.optim.Adam(m.parameters(),lr=identity['lr']); start=0; best=-1; best_error=float("inf"); best_step=0; history=[]
    if resume:
        s=torch.load(out/'optimizer.pt',weights_only=True)
        if s['identity']!=identity or not 0<=s['step']<=target:raise ValueError('incompatible resume')
        m.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);start=s['step'];best=s['best'];best_error=s['best_error'];best_step=s['selected'];history=s['history']
    else:out.mkdir(parents=True,exist_ok=False)
    def state(step):return dict(identity=identity,step=step,model=m.state_dict(),optimizer=opt.state_dict(),best=best,best_error=best_error,selected=best_step,history=history)
    def assess(step):
        nonlocal best,best_step,best_error
        correct,den=v.total(score(m,val));vx,vy=values(val)
        with torch.no_grad(): error=float((m(vx)-vy).square().mean())
        history.append(dict(step=step,correct=correct,total=den,mse=error))
        if correct>best or (correct==best and error<best_error):
            best=correct;best_error=error;best_step=step;v.atomic(state(step),out/'best.pt')
        v.atomic(state(step),out/'optimizer.pt')
    if not resume:assess(0)
    for step in range(start,target):
        opt.zero_grad();loss=((m(x)-y)/100).square().mean();loss.backward();opt.step()
        if (step+1)%100==0:assess(step+1)
        elif (step+1)%20==0 or step+1==target:v.atomic(state(step+1),out/'optimizer.pt')
    if not write:return m
    export(m,out/'last.safetensors');m.load_state_dict(torch.load(out/'best.pt',weights_only=True)['model']);export(m,out/'model.safetensors');export(m,out/'model-int8.safetensors',True)
    scores={fmt:{'train':score(mod,train),'validation':score(mod,val),'test':score(mod,test),'composition':composed_score(mod)} for fmt,mod in [('fp32',load(out/'model.safetensors',mode)),('int8_dequantized',load(out/'model-int8.safetensors',mode))]}
    report=dict(identity=identity,parameters=sum(p.numel() for p in m.parameters()),steps=target,selected_step=best_step,history=history,scores=scores,production_ready=False,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.name!='manifest.json'})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(mode,best_step,scores);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['linear','bilinear'],required=True);p.add_argument('--steps',type=int,default=1000);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.out,a.mode,a.steps,a.resume)
