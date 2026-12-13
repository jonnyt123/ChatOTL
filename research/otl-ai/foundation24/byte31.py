"""Independent neural byte continuation, learned soft attention shift with replay."""
import copy,json,pathlib,sys,random
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from byte_response import ByteResponse,aligned,encode,assess,freeze,tc,rc,t,PAD,BOS,EOS,N,M,ROOT
sys.path.insert(0,str(ROOT/'foundation25'))
from fresh31 import fresh
class ShiftByte(ByteResponse):
    def __init__(self,vocab):
        super().__init__(vocab);self.byte_shift=nn.Parameter(torch.zeros(()))
    def byte_decode(self,x,z,valid,initial,y):
        h,_=self.byte_decoder(self.byte_embed(y),initial)
        allowed=(valid&(x<256))[:,None,:]
        raw=(self.byte_q(h)@self.byte_k(z).transpose(1,2)/96**.5).masked_fill(~allowed,-torch.inf)
        base=raw.softmax(-1)
        # Prior decoder time-step's attention, shifted by one source byte.
        # Uses only previous autoregressive state; no labels at inference.
        shifted=F.pad(base[:,:-1,:-1],(1,0),value=0)
        prior=F.pad(shifted.clamp_min(1e-6).log(),(0,0,1,0),value=0)
        logatt=(raw+self.byte_shift.clamp(0,1)*prior).log_softmax(-1)
        a=logatt.exp();features=torch.cat([h,a@z],-1)
        lm=self.byte_out(features).log_softmax(-1);g=self.byte_gate(features)
        cp=torch.zeros_like(lm).scatter_add(2,x[:,None,:].expand(-1,y.shape[1],-1),a)
        return torch.logaddexp(lm+F.logsigmoid(-g),cp.clamp_min(1e-30).log()+F.logsigmoid(g)),logatt,g.squeeze(-1)
def train(m,o,replay,new,r,steps):
    m.train();targets=aligned_count=0;losses=[]
    for i in range(steps):
        rr=[r.choice(replay) for _ in range(12)]+[r.choice(new) for _ in range(4)]
        x,y,target,label=[torch.tensor(v) for v in zip(*rr)]
        o.zero_grad(set_to_none=True);z,v,init=m.byte_encode(x);log,att,g=m.byte_decode(x,z,v,init,y)
        mask=target!=PAD;nll=-(log.gather(2,target.unsqueeze(-1)).squeeze(-1)*mask).sum(1)/mask.sum(1)
        loss=nll.mean();a=label>=0
        if a.any():loss=loss+.35*(-att[a].gather(1,label[a].unsqueeze(1)).mean())+.1*F.softplus(-g[a]).mean()
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        targets+=int(mask.sum());aligned_count+=int(a.sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F31_BYTE_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'examples':steps*16,'byte_targets':targets,'aligned_targets':aligned_count,'shift':float(m.byte_shift.detach()),'loss':sum(losses[-400:])/min(400,len(losses))}
def main():
    parent,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(310071);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=ByteResponse
    for line in (parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(parent/n)==h
    old,oo,r,start=tc.load_checkpoint(parent/'byte-step156640.pt');assert start==156640
    assert tc.state_equal(old.state_dict(),load_file(str(parent/'byte-fp32.safetensors')));rc.verify_quant(old,parent/'byte-int8.safetensors')
    prev=json.loads((parent/'benchmark.json').read_text());tests={k:v['cases'] for k,v in prev['tests'].items()}
    prior=t.read_jsonl(parent/'training.jsonl')
    blocked={t.norm(v['prompt']) for rr in tests.values() for v in rr};seen={t.norm(v['prompt']) for v in prior}
    used_answers={v['answer'] for v in prior}
    held=[]
    for v in aligned.novel(1024,310074,True):
        k=t.norm(v['prompt'])
        if k not in seen|blocked and v['answer'] not in used_answers and encode(v) is not None:
            held.append(v);blocked.add(k)
        if len(held)==512:break
    assert len(held)>=256
    tests['fresh31']=held
    answers={v['answer'] for rr in tests.values() for v in rr}
    replay=[z for v in prior if t.norm(v['prompt']) not in blocked and v['answer'] not in answers and (z:=encode(v)) is not None]
    new=[];raw=[]
    for v in aligned.novel(24000,310073,False):
        k=t.norm(v['prompt']);z=encode(v)
        if k in seen|blocked or v['answer'] in answers or z is None:continue
        seen.add(k);new.append(z);raw.append(v)
    assert len(replay)>=12000 and len(new)>=8000
    m=ShiftByte(old.vocab);o=tc.optimizer(m);dst=dict(m.named_parameters())
    with torch.no_grad():
        for k,v in old.named_parameters():
            dst[k].copy_(v);o.state[dst[k]]=copy.deepcopy(oo.state[v]);assert torch.equal(dst[k],v)
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        x,y,z,l=[torch.tensor(v) for v in zip(*replay[:4])]
        def logits(q):
            a,b,c=q.byte_encode(x);return q.byte_decode(x,a,b,c,y)[0]
        old.eval();m.eval();delta=float((logits(old)-logits(m)).abs().max());assert delta<1e-6,delta
    baseline={k:assess(old,v) for k,v in tests.items()}
    freeze(m);tc.Model=ShiftByte
    frozen={k:v.detach().clone() for k,v in dst.items() if not v.requires_grad}
    moments={k:copy.deepcopy(o.state[dst[k]]) for k in frozen}
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA));fset,meta=fresh(out.parent/'fresh',tok);causal=tc.evaluate(old,*fset)
    stages=[]
    for i,lr in enumerate((.00015,.00008,.000035),1):
        for g in o.param_groups:g['lr']=lr
        stages.append(train(m,o,replay,new,r,2000));step=start+2000*i;cp=out/f'byte-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
    for k,v in frozen.items():assert torch.equal(v,dst[k]) and tc.state_equal(moments[k],o.state[dst[k]])
    assert tc.evaluate(m,*fset)==causal
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    train(x,xo,replay,new,xr,8);train(y,yo,replay,new,yr,4);tmp=out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,replay,new,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(out/'byte-fp32.safetensors'));qm=tc.quantize(m,out/'byte-int8.safetensors');rc.verify_quant(m,out/'byte-int8.safetensors')
    report={'scope':'specialized byte sequence generation with learned one-byte soft attention shift, no rule-based answer extraction','parent_step':start,'selected_step':step,'actual_updates':6000,'migration_max_logit_delta':delta,'replay_examples':len(replay),'new_examples':len(new),'stages':stages,'baseline_tests':baseline,'tests':{k:assess(m,v) for k,v in tests.items()},'int8_tests':{k:assess(qm,v) for k,v in tests.items()},'fresh_holdout':meta,'fresh_fp32':causal,'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (out/'new-training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in raw))
    (out/'config.json').write_text(json.dumps(json.loads((parent/'config.json').read_text())|{'byte_architecture':'ShiftByte'},indent=2)+'\n')
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F31_BYTE_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','baseline_tests','tests','int8_tests')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('baseline_tests','tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
