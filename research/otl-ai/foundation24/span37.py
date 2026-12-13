"""Specialized neural contiguous-byte-span selection; separate from autoregressive generation.
Only unique training spans supply boundary labels. Inference learns source coordinates,
does not parse delimiters or inspect expected answers. Parent interface is frozen.
"""
import copy,json,pathlib,sys,random
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from byte_response import ByteResponse,aligned,encode,assess,tc,rc,t,PAD,BOS,EOS,N,M,ROOT
sys.path.insert(0,str(ROOT/'foundation25'))
from fresh34 import fresh

class SpanByte(ByteResponse):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.byte_span_start=nn.Linear(192,1)
        self.byte_span_end=nn.Linear(192,1)
        self.byte_span_q=nn.Linear(192,32,bias=False)
        self.byte_span_k=nn.Linear(192,32,bias=False)
        self.byte_span_length=nn.Parameter(torch.zeros(M-1))
    def spans(self,x):
        with torch.no_grad():z,valid,_=self.byte_encode(x)
        B,T,D=z.shape;offset=torch.arange(M-1,device=x.device)
        end=torch.arange(T,device=x.device)[:,None]+offset[None,:]
        idx=end.clamp(max=T-1)
        allowed=valid&(x<256)
        mask=allowed[:,:,None]&allowed[:,idx]&(end<T)[None,:,:]
        q=self.byte_span_q(z);k=self.byte_span_k(z)
        score=self.byte_span_start(z).squeeze(-1)[:,:,None]+self.byte_span_end(z).squeeze(-1)[:,idx]
        score=score+(q[:,:,None,:]*k[:,idx,:]).sum(-1)/32**.5+self.byte_span_length
        return score.masked_fill(~mask,-torch.inf)
def freeze(m):
    for k,v in m.named_parameters():v.requires_grad_(k.startswith('byte_span_'))
def span_row(v):
    z=encode(v)
    if z is None or z[3][0]<0:return None
    x,y,target,label=z;n=target.index(EOS);assert 1<=n<M and label[n-1]==label[0]+n-1
    return x,label[0],n-1
def batches(rows):
    x,a,b=zip(*rows);T=max(v.index(EOS)+1 for v in x)
    return torch.tensor([v[:T] for v in x]),torch.tensor(a),torch.tensor(b)
def train(m,o,old,new,r,steps):
    m.train();targets=correct=0;losses=[]
    for i in range(steps):
        x,a,b=batches([r.choice(old) for _ in range(8)]+[r.choice(new) for _ in range(8)])
        o.zero_grad(set_to_none=True);score=m.spans(x).flatten(1);y=a*(M-1)+b
        loss=F.cross_entropy(score,y);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        targets+=len(x);correct+=int((score.argmax(1)==y).sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F37_SPAN_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'span_targets':targets,'training_exact':correct,'last_loss':sum(losses[-400:])/min(400,len(losses))}
def novel(n,seed,held):
    r=random.Random(seed);rows=[];seen=set()
    alphabet='abcdefghijklmnopqrstuvwxyz'
    def word():return ''.join(r.choice(alphabet+'0123456789') for _ in range(r.randrange(4,13)))
    while len(rows)<n:
        a,b,c=word(),word(),word();j=r.randrange(3);vals=[a,b,c];k=len(rows)%4
        if len(set(vals))!=3:continue
        if held:
            forms=[(f'Transcribe the literal enclosed in braces: {{{a}}}.',a),(f'Choose item {j+1}: {a} | {b} | {c}.',vals[j]),(f'Slots X:{a}, Y:{b}, Z:{c}. Retrieve slot {["X","Y","Z"][j]}.',vals[j]),(f'The ordered values are {a}, {b}, {c}. Give only the central value.',b)]
        else:
            forms=[(r.choice([f'Copy this value: <{a}>.',f'The supplied code is "{a}". Reproduce it exactly.',f'Write just the literal [{a}].']),a),(f'List: {a} / {b} / {c}. Select entry {j+1}.',vals[j]),(f'Labels X={a}; Y={b}; Z={c}. Return the code for {["X","Y","Z"][j]}.',vals[j]),(f'Between {a} and {c} sits {b}. Copy that identifier.',b)]
        q,ans=forms[k];q+='\nAnswer:'
        if q in seen:continue
        seen.add(q);rows.append({'prompt':q,'answer':ans,'kind':'span37','task':k})
    return rows
@torch.no_grad()
def span_assess(m,rows):
    m.eval();results=[]
    for i in range(0,len(rows),32):
        group=rows[i:i+32];data=[]
        for v in group:
            a=list(v['prompt'].encode());assert a and len(a)+2<=N
            x=[BOS]+a+[EOS];data.append(x+[PAD]*(N-len(x)))
        x=torch.tensor(data);T=max(v.index(EOS)+1 for v in data);x=x[:,:T]
        score=m.spans(x).flatten(1);pred=score.argmax(1).tolist()
        for v,a,k in zip(group,x.tolist(),pred):
            start,length=divmod(k,M-1);p=bytes(a[start:start+length+1]).decode('utf-8',errors='replace')
            results.append({**v,'prediction':p,'exact':p==v['answer']})
    return {'total':len(results),'exact':sum(v['exact'] for v in results),'by_task':{str(k):{'total':sum(v.get('task')==k for v in results),'exact':sum(v.get('task')==k and v['exact'] for v in results)} for k in range(4)},'cases':results}
def main():
    parent,rejected,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(370071);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=ByteResponse
    for root in (parent,rejected):
        for line in (root/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    old,oo,r,start=tc.load_checkpoint(parent/'byte-step156640.pt');assert start==156640
    assert tc.state_equal(old.state_dict(),load_file(str(parent/'byte-fp32.safetensors')));rc.verify_quant(old,parent/'byte-int8.safetensors')
    prev=json.loads((parent/'benchmark.json').read_text());tests={k:v['cases'] for k,v in prev['tests'].items()}
    tests['fresh34']=json.loads((rejected/'benchmark.json').read_text())['tests']['fresh34']['cases']
    prior=t.read_jsonl(parent/'training.jsonl');used={t.norm(v['prompt']) for v in prior};answers={v['answer'] for v in prior}
    blocked={t.norm(v['prompt']) for rr in tests.values() for v in rr}
    held=[]
    for v in novel(2048,370074,True):
        if t.norm(v['prompt']) in used|blocked or v['answer'] in answers or span_row(v) is None:continue
        blocked.add(t.norm(v['prompt']));held.append(v)
        if len(held)==512:break
    assert len(held)==512;tests['fresh37']=held
    answers={v['answer'] for rr in tests.values() for v in rr}
    replay=[z for v in prior if t.norm(v['prompt']) not in blocked and v['answer'] not in answers and (z:=span_row(v)) is not None]
    raw=[];new=[]
    for v in novel(16000,370073,False):
        key=t.norm(v['prompt']);z=span_row(v)
        if key in used|blocked or v['answer'] in answers or z is None:continue
        used.add(key);new.append(z);raw.append(v)
    assert len(replay)>=12000 and len(new)>=12000
    m=SpanByte(old.vocab);o=tc.optimizer(m);dst=dict(m.named_parameters())
    with torch.no_grad():
        for k,v in old.named_parameters():
            dst[k].copy_(v);o.state[dst[k]]=copy.deepcopy(oo.state[v]);assert torch.equal(dst[k],v)
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        x=torch.tensor([[BOS]+list(b'Identifier: [abc].')+[EOS]]);y=torch.tensor([[BOS,97,98]])
        old.eval();m.eval();delta=float((old.byte_decode(x,*old.byte_encode(x),y)[0]-m.byte_decode(x,*m.byte_encode(x),y)[0]).abs().max());assert delta==0
    tc.Model=SpanByte;freeze(m)
    frozen={k:v.detach().clone() for k,v in dst.items() if not v.requires_grad}
    moments={k:copy.deepcopy(o.state[dst[k]]) for k in frozen}
    baseline={k:span_assess(m,v) for k,v in tests.items()}
    # Selection pool uses training templates and a separate seed, not held-out forms.
    select=[];training_answers={v['answer'] for v in prior+raw}
    for v in novel(2048,370075,False):
        if t.norm(v['prompt']) in used|blocked or v['answer'] in answers|training_answers or span_row(v) is None:continue
        select.append(v)
        if len(select)==512:break
    assert len(select)==512
    stages=[]
    for i,lr in enumerate((.001,.0005,.0002),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,replay,new,r,2000);step=start+2000*i;cp=out/f'byte-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);sel=span_assess(m,select)
        stages.append({'step':step,'training':tr,'selection_exact':sel['exact'],'checkpoint':cp.name})
    best=max(stages,key=lambda v:(v['selection_exact'],-v['step']));cp=out/best['checkpoint'];m,o,r,step=tc.load_checkpoint(cp);freeze(m);dst=dict(m.named_parameters())
    for k,v in frozen.items():assert torch.equal(v,dst[k]) and tc.state_equal(moments[k],o.state[dst[k]])
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    train(x,xo,replay,new,xr,8);train(y,yo,replay,new,yr,4);tmp=out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,replay,new,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(out/'byte-fp32.safetensors'));qm=tc.quantize(m,out/'byte-int8.safetensors');rc.verify_quant(m,out/'byte-int8.safetensors')
    report={'scope':'learned contiguous source span head; original causal, factual and autoregressive byte interfaces frozen; no general generation or intent qualification','parent_step':start,'selected_step':step,'actual_updates':6000,'migration_byte_logit_delta':delta,'replay_examples':len(replay),'new_examples':len(new),'stages':stages,'baseline_span':baseline,'original_autoregressive':{k:assess(old,v) for k,v in tests.items()},'span_tests':{k:span_assess(m,v) for k,v in tests.items()},'span_int8':{k:span_assess(qm,v) for k,v in tests.items()},'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (out/'new-training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in raw));(out/'selection.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in select))
    (out/'config.json').write_text(json.dumps(json.loads((parent/'config.json').read_text())|{'byte_architecture':'SpanByte','span_max_bytes':M-1},indent=2)+'\n')
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F37_SPAN_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('baseline_span','original_autoregressive','span_tests','span_int8')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('baseline_span','original_autoregressive','span_tests','span_int8')}),flush=True)
if __name__=='__main__':main()
