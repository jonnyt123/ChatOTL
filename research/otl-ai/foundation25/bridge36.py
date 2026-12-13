"""Noise-augmented parser continuation; only original training templates."""
import hashlib,json,pathlib,random,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import bridge35 as b
from digit35 import Digit,equal
@torch.no_grad()
def parse(m,rr):
    m.eval();out=[]
    for j in range(0,len(rr),128):
        batch=rr[j:j+128];x,_,_,l=b.encode(batch);tags,ops=m(x,l)
        for row,t,op in zip(batch,tags,ops.argmax(-1).tolist()):
            tt=b.tokens(row['prompt']);nums=[i for i,w in enumerate(tt) if w.isdigit()]
            if op==2 or len(nums)!=2:out.append(None);continue
            i,k=nums
            if t[i,1]+t[k,2]<t[k,1]+t[i,2]:i,k=k,i
            a,c=int(tt[i]),int(tt[k]);out.append((op,a,c) if op==0 or a>=c else None)
    return out

def train(m,o,data,r,steps):
    m.train();losses=[]
    essential={b.VOC[w] for w in ('add','plus','sum','total','+','subtract','minus','-','difference','reduce','away','from','to','by','multiply','divide','times','compare','greater','and') if w in b.VOC}
    for _ in range(steps):
        ids=r.choices(range(len(data[0])),k=64);xx=[];yy=[];oo=[];ll=[]
        for i in ids:
            x=data[0][i,:data[3][i]].tolist();t=data[1][i,:data[3][i]].tolist();a=[];z=[]
            for token,tag in zip(x,t):
                if len(a)<b.MAX-2 and r.random()<.18:a.append(1);z.append(0)
                if token not in essential and token!=2 and r.random()<.35:token=1
                a.append(token);z.append(tag)
            a=a[:b.MAX];z=z[:b.MAX];ll.append(len(a));xx.append(a+[0]*(b.MAX-len(a)));yy.append(z+[-100]*(b.MAX-len(z)));oo.append(int(data[2][i]))
        x,t,p,l=map(torch.tensor,(xx,yy,oo,ll));o.zero_grad(set_to_none=True);a,c=m(x,l)
        ce=F.cross_entropy(a.reshape(-1,3),t.flatten(),ignore_index=-100,reduction='none').reshape_as(t);w=1+3*(x==2);loss=(ce*w).sum()/(w*(t!=-100)).sum()+F.cross_entropy(c,p)
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step();losses.append(float(loss.detach()))
    return {'updates':steps,'example_exposures':64*steps,'last_loss':sum(losses[-100:])/min(100,len(losses))}

def main():
    parent,corepath,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(360291);torch.use_deterministic_algorithms(True)
    for line in (parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and hashlib.sha256((parent/n).read_bytes()).hexdigest()==h
    m,o,r,start=b.restore(parent/'parser-step600.pt');assert start==600 and equal(m.state_dict(),load_file(str(parent/'parser-fp32.safetensors')))
    core=Digit();core.load_state_dict(load_file(str(corepath)));core.eval();frozen={k:v.clone() for k,v in core.state_dict().items()}
    trainrows=[json.loads(x) for x in (parent/'train.jsonl').open()];assert len(trainrows)==6000
    select=b.rows(350293,512,b.SELECT,'select');test={'heldout':b.rows(350294,1024,b.HELD,'held'),'range':b.rows(350295,1024,b.HELD,'range')};test.update({f'{n}_digit':b.rows(350300+n,1024,b.HELD,'length',n) for n in (3,6,9)})
    assert not {v['template'] for v in trainrows}&{v['template'] for v in select+test['heldout']}
    b.parse=parse;data=b.encode(trainrows);baseline={k:b.assess(m,core,v) for k,v in test.items()};stages=[]
    for i,lr in enumerate((.001,.0005,.0002),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,data,r,200);step=start+200*i;cp=out/f'parser-step{step}.pt';b.save(cp,m,o,r,step);sel=b.assess(m,core,select);stages.append({'step':step,'training':tr,'selection':{k:v for k,v in sel.items() if k!='cases'},'checkpoint':cp.name});print(stages[-1],flush=True)
    best=max(stages,key=lambda v:(v['selection']['supported_exact']+v['selection']['unsupported_rejected'],v['step']));cp=out/best['checkpoint'];m,o,r,step=b.restore(cp)
    x,xo,xr,_=b.restore(cp);y,yo,yr,_=b.restore(cp);train(x,xo,data,xr,8);train(y,yo,data,yr,4);tmp=out/'recovery.pt';b.save(tmp,y,yo,yr,step+4);y,yo,yr,_=b.restore(tmp);train(y,yo,data,yr,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate();assert equal(core.state_dict(),frozen)
    fp={k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'parser-fp32.safetensors'));assert equal(fp,load_file(str(out/'parser-fp32.safetensors')))
    report={'scope':'same training templates, token augmentation only; F35 panels reused for regression; constrained assignment among two numeric tokens; no broad language claim','actual_updates':600,'parent_step':start,'selected_step':step,'stages':stages,'baseline_constrained':baseline,'final':{k:b.assess(m,core,v) for k,v in test.items()},'core_sha256':hashlib.sha256(corepath.read_bytes()).hexdigest(),'core_unchanged':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())))
    print(json.dumps({k:v for k,v in report.items() if k not in ('baseline_constrained','final')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('baseline_constrained','final')}),flush=True)
if __name__=='__main__':main()
