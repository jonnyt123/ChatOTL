"""Independent neural byte continuation, learned soft attention shift with replay."""
import copy,json,pathlib,sys,random
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from byte_response import ByteResponse,aligned,encode,assess,freeze,tc,rc,t,PAD,BOS,EOS,N,M,ROOT
sys.path.insert(0,str(ROOT/'foundation25'))
from fresh34 import fresh
def train(m,o,replay,new,r,steps,teacher):
    m.train();targets=aligned_count=0;losses=[]
    for i in range(steps):
        rr=[r.choice(replay) for _ in range(12)]+[r.choice(new) for _ in range(4)]
        x,y,target,label=[torch.tensor(v) for v in zip(*rr)]
        o.zero_grad(set_to_none=True);z,v,init=m.byte_encode(x);log,att,g=m.byte_decode(x,z,v,init,y)
        mask=target!=PAD;nll=-(log.gather(2,target.unsqueeze(-1)).squeeze(-1)*mask).sum(1)/mask.sum(1)
        loss=nll.mean();a=label>=0
        with torch.no_grad():
            tz,tv,ti=teacher.byte_encode(x[:12]);prior=teacher.byte_decode(x[:12],tz,tv,ti,y[:12])[0]
        # Preserve the original decoder distribution on replay tokens.
        kl=F.kl_div(log[:12][mask[:12]],prior[mask[:12]],log_target=True,reduction='batchmean')
        loss=loss+.8*kl
        if a.any():loss=loss+.15*(-att[a].gather(1,label[a].unsqueeze(1)).mean())+.1*F.softplus(-g[a]).mean()
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        targets+=int(mask.sum());aligned_count+=int(a.sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F34_BYTE_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'examples':steps*16,'byte_targets':targets,'aligned_targets':aligned_count,'loss':sum(losses[-400:])/min(400,len(losses))}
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
    for v in aligned.novel(1024,340074,True):
        k=t.norm(v['prompt'])
        if k not in seen|blocked and v['answer'] not in used_answers and encode(v) is not None:
            held.append(v);blocked.add(k)
        if len(held)==512:break
    assert len(held)>=256
    tests['fresh34']=held
    answers={v['answer'] for rr in tests.values() for v in rr}
    replay=[z for v in prior if t.norm(v['prompt']) not in blocked and v['answer'] not in answers and (z:=encode(v)) is not None]
    new=[];raw=[]
    for v in aligned.novel(24000,340073,False):
        k=t.norm(v['prompt']);z=encode(v)
        if k in seen|blocked or v['answer'] in answers or z is None:continue
        seen.add(k);new.append(z);raw.append(v)
    assert len(replay)>=12000 and len(new)>=8000
    teacher=copy.deepcopy(old).eval()
    for v in teacher.parameters():v.requires_grad_(False)
    m,o=old,oo;dst=dict(m.named_parameters());delta=0.
    baseline={k:assess(old,v) for k,v in tests.items()}
    freeze(m);tc.Model=ByteResponse
    frozen={k:v.detach().clone() for k,v in dst.items() if not v.requires_grad}
    moments={k:copy.deepcopy(o.state[dst[k]]) for k in frozen}
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA));fset,meta=fresh(out.parent/'fresh',tok);causal=tc.evaluate(old,*fset)
    stages=[]
    for i,lr in enumerate((.000035,.00002,.00001),1):
        for g in o.param_groups:g['lr']=lr
        stages.append(train(m,o,replay,new,r,2000,teacher));step=start+2000*i;cp=out/f'byte-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
    for k,v in frozen.items():assert torch.equal(v,dst[k]) and tc.state_equal(moments[k],o.state[dst[k]])
    assert tc.evaluate(m,*fset)==causal
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    train(x,xo,replay,new,xr,8,teacher);train(y,yo,replay,new,yr,4,teacher);tmp=out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,replay,new,yr,4,teacher);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(out/'byte-fp32.safetensors'));qm=tc.quantize(m,out/'byte-int8.safetensors');rc.verify_quant(m,out/'byte-int8.safetensors')
    report={'scope':'same-architecture byte continuation with frozen teacher distribution retention on replay','parent_step':start,'selected_step':step,'actual_updates':6000,'migration_max_logit_delta':delta,'replay_examples':len(replay),'new_examples':len(new),'stages':stages,'baseline_tests':baseline,'tests':{k:assess(m,v) for k,v in tests.items()},'int8_tests':{k:assess(qm,v) for k,v in tests.items()},'fresh_holdout':meta,'fresh_fp32':causal,'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (out/'new-training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in raw))
    (out/'config.json').write_text(json.dumps(json.loads((parent/'config.json').read_text())|{'byte_architecture':'ByteResponse'},indent=2)+'\n')
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F34_BYTE_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','baseline_tests','tests','int8_tests')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('baseline_tests','tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
