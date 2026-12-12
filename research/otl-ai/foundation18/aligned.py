"""Supervised neural copy repair; no rule-based extraction at inference.
Extra loss teaches prompt-token pointer mass and gating, only on answer targets.
Preserve the original tagged model and frozen ordinary language path.
"""
import argparse,json,pathlib,sys,random
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation17'))
import tagged as t
from fresh18 import fresh
rc=t.rc;tc=t.tc
class Aligned(t.Tagged):
    def forward(self,x):
        if not bool((x==tc.SEP).any()):return super().forward(x)
        marker=x==tc.SEP;active=marker.cumsum(1)>0
        emb=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))+marker.unsqueeze(-1)*self.task_sep
        h=emb
        for b,ad in zip(self.blocks,self.task_adapter):
            h=b(h);h=h+ad(h)*active.unsqueeze(-1)
        h=self.norm(h);logits=F.linear(h,self.embed.weight);lm=logits.log_softmax(-1)
        scores=self.task_q(h)@self.task_k(emb).transpose(-1,-2)/(48**.5)
        pos=torch.arange(x.shape[1],device=x.device)
        prompt=(~active)&(x!=tc.PAD);allowed=(pos[None,:]<=pos[:,None])[None,:,:]&prompt[:,None,:];allowed[:,:,0]=True
        att=scores.masked_fill(~allowed,-torch.inf).softmax(-1)
        cp=torch.zeros_like(lm).scatter_add(2,x[:,None,:].expand(-1,x.shape[1],-1),att)
        gate=self.task_gate(h)
        if self.training:self.pointer=(cp,gate)
        mixed=torch.logaddexp(lm+F.logsigmoid(-gate),cp.clamp_min(1e-30).log()+F.logsigmoid(gate))
        return torch.where(active.unsqueeze(-1),mixed,logits)
def train(m,o,rows,rng,steps):
    m.train();targets=aligned=0;losses=[]
    for i in range(steps):
        rr=[rng.choice(rows) for _ in range(8)];x=torch.tensor([a for a,b in rr]);y=torch.tensor([b for a,b in rr])
        o.zero_grad(set_to_none=True);z=m(x);cp,gate=m.pointer
        valid=y!=tc.PAD
        prompt=(x==tc.SEP).cumsum(1)==0
        matches=((x[:,None,:]==y[:,:,None])&prompt[:,None,:]).any(-1)&valid&(y!=tc.EOS)
        base=F.cross_entropy(z.reshape(-1,1028),y.reshape(-1),ignore_index=tc.PAD)
        mass=cp.gather(-1,y.unsqueeze(-1)).squeeze(-1)
        pointer=-mass[matches].clamp_min(1e-12).log().mean() if matches.any() else base*0
        gating=F.binary_cross_entropy_with_logits(gate.squeeze(-1)[valid],matches[valid].float())
        loss=base+.35*pointer+.15*gating
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step();del m.pointer
        targets+=int(valid.sum());aligned+=int(matches.sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('ALIGN_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'response_targets':targets,'copy_eligible_targets':aligned,'last400_loss':sum(losses[-400:])/min(400,len(losses))}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','out','source'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(180055);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=Aligned
    for root in (a.parent,a.source):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'tagged-step102640.pt');assert start==102640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'tagged-fp32.safetensors')));rc.verify_quant(m,a.parent/'tagged-int8.safetensors')
    t.freeze(m)
    original={n:p.detach().clone() for n,p in m.named_parameters() if not p.requires_grad}
    moments={n:{k:v.clone() if torch.is_tensor(v) else v for k,v in o.state[p].items()} for n,p in m.named_parameters() if n in original}
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prior=t.read_jsonl(a.parent/'instruction-train.jsonl');assert len(prior)==67664
    held=t.read_jsonl(a.parent/'nonce-heldout.jsonl');source=t.read_jsonl(a.source/'source-heldout.jsonl')
    forbidden_answers={c['answer'] for c in prior+held}
    novel=[x for x in t.nonce_cases(512,180062,True) if x['answer'] not in forbidden_answers][:128];assert len(novel)==128
    tests={'source':source,'previous_nonce':held,'fresh_nonce':novel}
    for phase in (14,16,17):
        path=ROOT/f'foundation{phase}'/('independent-cases.json' if phase==14 else 'authored-cases.json')
        tests[f'authored{phase}']=json.loads(path.read_text())['cases']
    blocked={t.norm(x['prompt']) for v in tests.values() for x in v}
    trainkeys={t.norm(x['prompt']) for x in prior};assert not blocked&trainkeys
    # Include all previous data and an additional diverse nonce pool, preserving the
    # held-out initial-character family. No test answers are added.
    extra=[]
    for x in t.nonce_cases(16000,180061):
        k=t.norm(x['prompt'])
        if k in trainkeys or k in blocked or x['answer'] in {c['answer'] for c in held+novel}:continue
        if not t.encoded(tok,[x]):continue
        extra.append(x);trainkeys.add(k)
    training=prior+extra;rows=t.encoded(tok,training);assert len(rows)==len(training)
    fset,meta=fresh(a.out.parent/'fresh',tok);baseline=tc.evaluate(m,*fset);basetests={k:t.assess(m,tok,v,True) for k,v in tests.items()}
    stages=[]
    for i,lr in enumerate((.0005,.00025,.00012),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,rows,r,3000);step=start+3000*i;cp=a.out/f'aligned-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        stages.append({'step':step,'checkpoint':cp.name,'training':tr});print('ALIGN_STAGE',json.dumps(stages[-1]),flush=True)
    best=a.out/stages[-1]['checkpoint'];m,o,r,step=tc.load_checkpoint(best);t.freeze(m)
    for n,p in m.named_parameters():
        if n in original:assert torch.equal(p,original[n]) and tc.state_equal(o.state[p],moments[n])
    final=tc.evaluate(m,*fset);assert final==baseline
    finaltests={k:t.assess(m,tok,v,True) for k,v in tests.items()}
    x,xo,xr,_=tc.load_checkpoint(best);y,yo,yr,_=tc.load_checkpoint(best);t.freeze(x);t.freeze(y)
    train(x,xo,rows,xr,8);train(y,yo,rows,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);t.freeze(y);train(y,yo,rows,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'aligned-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'aligned-int8.safetensors');rc.verify_quant(m,a.out/'aligned-int8.safetensors')
    qtests={k:t.assess(qm,tok,v,True) for k,v in tests.items()};qfresh=tc.evaluate(qm,*fset)
    (a.out/'instruction-train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in training))
    (a.out/'fresh-nonce.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in novel))
    report={'parent_step':start,'selected_step':step,'selected_checkpoint':best.name,'updates':9000,'training_examples':len(training),'new_examples':len(extra),'stages':stages,'fresh_holdout':meta,'baseline_fresh':baseline,'final_fresh':final,'int8_fresh':qfresh,'baseline_tests':basetests,'final_tests':finaltests,'int8_tests':qtests,'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked','historical_admission':0}
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':96,'layers':8,'width':96,'heads':4,'ff':768,'instruction_separator_id':tc.SEP,'copy_alignment_training':True},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F18_ALIGN_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','fresh_holdout','baseline_tests','final_tests','int8_tests')}|{k:{n:{'exact':v['exact'],'strict':v['strict'],'total':v['total'],'metrics':v['metrics']} for n,v in report[k].items()} for k in ('baseline_tests','final_tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
