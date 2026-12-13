"""Foundation17 capacity continuation, preserving all prior learned rows.
Every stage retained, fresh test not used for selection. Research only.
"""
import argparse,copy,json,pathlib,sys
import torch
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation16'));sys.path.insert(0,str(ROOT/'foundation15'))
import depth,wideff
sys.path.insert(0,str(ROOT/'foundation17'))
sys.path.insert(0,str(ROOT/'foundation21'))
sys.path.insert(0,str(ROOT/'foundation22'))
sys.path.insert(0,str(ROOT/'foundation23'))
sys.path.insert(0,str(ROOT/'foundation24'))
from corpus30 import load
from fresh34 import fresh
from verify_models import checks,order_pairs,order_eval
rc=depth.rc;tc=rc.tc;diag=depth.diag
Base=depth.BaseModel;Wide=wideff.WideFF
class Deep12(Wide):
    def __init__(self,vocab):
        super().__init__(vocab)
        for i in range(4):
            b=tc.Block()
            b.ff=torch.nn.Sequential(torch.nn.Linear(96,768),torch.nn.GELU(),torch.nn.Linear(768,96))
            b.apply(self.init);self.blocks.append(b)
def expand(old,oo):
    m=Deep12(old.vocab);o=tc.optimizer(m)
    with torch.no_grad():
        dest=dict(m.named_parameters())
        for name,p in old.named_parameters():
            q=dest[name];q.copy_(p);o.state[q]=copy.deepcopy(oo.state[p])
            assert torch.equal(q,p) and tc.state_equal(o.state[q],oo.state[p])
        for b in list(m.blocks)[8:]:
            b.proj.weight.zero_();b.proj.bias.zero_();b.ff[-1].weight.zero_();b.ff[-1].bias.zero_()
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        old.eval();m.eval();g=torch.Generator().manual_seed(170012)
        delta=max(float((old(x)-m(x)).abs().max()) for x in [torch.randint(0,1028,(4,n),generator=g) for n in (1,32,96)])
        assert delta<1e-6
    return m,o,{'old_parameters':sum(p.numel() for p in old.parameters()),'new_parameters':sum(p.numel() for p in m.parameters()),'max_logit_delta':delta,'existing_moments_exact':True,'new_moments_lazy':True}
def end_batch(docs,rng):
    data=[]
    for i in range(8):
        s=rng.choice(docs)
        if i==7:
            start=max(0,len(s)-tc.CONTEXT-1)
        elif i==6 and len(s)>tc.CONTEXT+16:
            # Hard negative: complete-looking sentence near the true ending, but not EOS.
            lo=max(0,len(s)-tc.CONTEXT-128);hi=len(s)-tc.CONTEXT-2
            start=rng.randrange(lo,hi+1)
        else:start=rng.randrange(max(1,len(s)-tc.CONTEXT))
        a=list(s[start:start+tc.CONTEXT+1]);data.append(a+[tc.PAD]*(tc.CONTEXT+1-len(a)))
    a=torch.tensor(data,dtype=torch.long);return a[:,:-1],a[:,1:]
def calibrated_batch(docs,rng):
    # Alternate ordinary packed windows and explicit ending batches;
    # no positive-only oversampling of terminal boundaries.
    if rng.random()<.75:return rc.packed_batch(docs,rng)
    return end_batch(docs,rng)
@torch.no_grad()
def end_eval(m,docs):
    # Matched window lengths, one true EOS and one internal boundary
    # per eligible held-out document. Never choose thresholds on this set.
    import math
    m.eval();r=__import__('random').Random(230099);positive=[];negative=[]
    for s in docs:
        if len(s)<=193:continue
        assert s[-1]==tc.EOS
        k=r.randrange(96,len(s)-1)
        p=m(torch.tensor([list(s[-97:-1])]))[0,-1].log_softmax(-1)
        q=m(torch.tensor([list(s[k-96:k])]))[0,-1].log_softmax(-1)
        positive.append(float(p[tc.EOS]));negative.append(float(q[tc.EOS]))
    assert len(positive)>=200
    return {'documents':len(positive),'true_eos_nll':-sum(positive)/len(positive),'mean_eos_probability_at_end':sum(math.exp(v) for v in positive)/len(positive),'mean_eos_probability_internal':sum(math.exp(v) for v in negative)/len(negative),'matched_pair_order_correct':sum(a>b for a,b in zip(positive,negative)),'premature_eos_probability_over_half':sum(v>math.log(.5) for v in negative)}

@torch.no_grad()
def narrative(m,docs):
    from torch.nn import functional as F
    m.eval();rows=[list(d[1:97]) for d in docs if len(d)>=97][:256];assert len(rows)>=128
    a=torch.tensor(rows);order=torch.cat((a[:,24:48],a[:,:24],a[:,48:]),1);other=torch.cat((a.roll(1,0)[:,:48],a[:,48:]),1)
    def score(x):
        out=[]
        for z in x.split(16):
            out.append(m(z[:,:-1])[:,71:].log_softmax(-1).gather(2,z[:,72:,None]).squeeze(-1).sum(1))
        return torch.cat(out)
    t,u,v=score(a),score(order),score(other)
    return {'stories':len(a),'order_correct':int((t>u).sum()),'unrelated_prefix_correct':int((t>v).sum()),'both_correct':int(((t>u)&(t>v)).sum()),'order_mean_margin':float((t-u).mean()),'unrelated_mean_margin':float((t-v).mean())}

def narrative_train(m,o,docs,r,steps,tag):
    """Causal replay plus true-vs-corrupted-prefix suffix ranking.
    Both corruptions preserve the exact suffix and target token sequence.
    """
    from torch.nn import functional as F
    import time
    m.train();targets=contrastive=rank_wins=0;losses=[];start=time.monotonic()
    for i in range(steps):
        x,y=rc.packed_batch(docs,r);o.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x).reshape(-1,m.vocab),y.reshape(-1),ignore_index=tc.PAD)
        targets+=int((y!=tc.PAD).sum())
        if i%2==0:
            stories=[]
            for _ in range(4):
                d=r.choice(docs)
                while len(d)<98:d=r.choice(docs)
                k=r.randrange(1,len(d)-96);stories.append(list(d[k:k+96]))
            a=torch.tensor(stories);order=torch.cat((a[:,24:48],a[:,:24],a[:,48:]),1)
            unrelated=torch.cat((a.roll(1,0)[:,:48],a[:,48:]),1)
            z=torch.cat((a,order,unrelated),0)
            log=m(z[:,:-1])[:,71:].log_softmax(-1)
            score=log.gather(2,z[:,72:,None]).squeeze(-1).mean(1)
            true,bad1,bad2=score.chunk(3)
            rank=.5*(F.softplus(.1-true+bad1).mean()+F.softplus(.1-true+bad2).mean())
            loss=loss+.08*rank-.15*true.mean()
            targets+=4*24;contrastive+=8;rank_wins+=int((true>bad1).sum()+(true>bad2).sum())
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F35_NARRATIVE_TRAIN',tag,i+1,sum(losses[-400:])/400,flush=True)
    return {'steps':steps,'target_exposures':targets,'contrastive_comparisons':contrastive,'contrastive_wins':rank_wins,'last_40_loss':sum(losses[-40:])/min(40,len(losses)),'seconds':time.monotonic()-start}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger','tail','longtail','newtail','tail22','tail23','tail24','tail25','tail27','tail29'):p.add_argument(n,type=pathlib.Path)
    p.add_argument('--mode',choices=('wide','ending','deep-continue'),required=True)
    p.add_argument('--steps',type=int,required=True)
    a=p.parse_args();assert a.steps>=2000 and a.steps%2000==0
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(170017);torch.use_deterministic_algorithms(True)
    tc.CONTEXT=96;tc.Model=Deep12 if a.mode=='deep-continue' else Wide
    stem='model';start_expected={'wide':372640,'ending':264640,'deep-continue':312640}[a.mode]
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/f'{stem}-step{start_expected}.pt');assert start==start_expected
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/f'{stem}-fp32.safetensors')))
    parent_checks=checks(a.parent,m,o);rc.verify_quant(m,a.parent/f'{stem}-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    freshset,meta=fresh(a.out.parent/'fresh',tok);pairs=order_pairs(freshset[1])
    base=rc.evaluate(m,sets);basefresh=tc.evaluate(m,*freshset);baseorder=order_eval(m,tok,pairs)
    basegen=diag.generations(m,tok,96);baseend=end_eval(m,freshset[0]);migration=None
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail,a.longtail,a.newtail,a.tail22,a.tail23,a.tail24,a.tail25,a.tail27,a.tail29);tc.batch=rc.packed_batch;tc.train=narrative_train
    assert a.mode=='wide'
    narrative_base=narrative(m,freshset[0]);selection_base=narrative(m,sets[1][0])
    # Report long-document behavior separately; model context is still 96.
    longset=tuple([x for x,s in zip(part,freshset[0]) if len(s)>768] for part in freshset)
    assert len(longset[0])>0
    longbase=tc.evaluate(m,*longset)
    stages=[];exposures=0;block=2000 if a.steps<=6000 else 6000
    assert a.steps%block==0
    for i in range(a.steps//block):
        lr=((.000025,.000018,.000012,.000008,.000005,.000003) if a.mode=='ending' else (.00004,.00003,.00002,.000012,.000008,.000005))[min(i,5)]
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,docs,r,block,'foundation35-narrative-'+a.mode+'-'+str(i+1));exposures+=tr['target_exposures'];step=start+(i+1)*block
        cp=a.out/f'model-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        ev=tc.evaluate(m,*sets[1]);narrative_selection=narrative(m,sets[1][0]);stages.append({'step':step,'lr':lr,'training':tr,'selection':ev,'narrative_selection':narrative_selection,'checkpoint':cp.name})
        print('F35_NARRATIVE_STAGE',json.dumps(stages[-1]),flush=True)
    eligible=[z for z in stages if z['selection']['perplexity']<=base['selection256']['perplexity']*1.01]
    best=max(eligible or stages,key=lambda z:(z['narrative_selection']['both_correct'],-z['selection']['perplexity']))
    m,o,r,step=tc.load_checkpoint(a.out/best['checkpoint'])
    final=rc.evaluate(m,sets);finalfresh=tc.evaluate(m,*freshset);finalorder=order_eval(m,tok,pairs);finalchecks=checks(a.out,m,o)
    x,xo,xr,_=tc.load_checkpoint(a.out/best['checkpoint']);y,yo,yr,_=tc.load_checkpoint(a.out/best['checkpoint'])
    tc.train(x,xo,docs,xr,8,'uninterrupted');tc.train(y,yo,docs,yr,4,'interrupted-a')
    temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);tc.train(y,yo,docs,yr,4,'interrupted-b');temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'model-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'model-int8.safetensors');rc.verify_quant(m,a.out/'model-int8.safetensors')
    quant=rc.evaluate(qm,sets);qfresh=tc.evaluate(qm,*freshset)
    config={'vocab':1028,'context':96,'layers':2 if a.mode=='small' else 12 if a.mode=='deep-continue' else 8,'width':96,'heads':4,'ff':256 if a.mode=='small' else 768,'tied_embedding':True}
    report={'mode':a.mode,'config':config,'parent_step':start,'parent_checks':parent_checks,'final_checks':finalchecks,'migration':migration,'actual_updates':a.steps,'additional_target_exposures':exposures,'selected_step':step,'selected_checkpoint':best['checkpoint'],'corpus':manifest,'stages':stages,'baseline':base,'final_fp32':final,'final_int8_dequantized':quant,'fresh_holdout':meta,'baseline_fresh':basefresh,'final_fresh':finalfresh,'int8_fresh':qfresh,'baseline_order':baseorder,'final_order':finalorder,'baseline_end':baseend,'final_end':end_eval(m,freshset[0]),'int8_end':end_eval(qm,freshset[0]),'sampling_policy':'causal replay with same-target corrupted-prefix ranking on alternating updates','narrative_baseline':narrative_base,'narrative_final':narrative(m,freshset[0]),'narrative_int8':narrative(qm,freshset[0]),'narrative_selection_baseline':selection_base,'selection_language_gate_passed':bool(eligible),'long_document_baseline':longbase,'long_document_final':tc.evaluate(m,*longset),'long_document_int8':tc.evaluate(qm,*longset),'context_limit':96,'baseline_generation':basegen,'final_generation':diag.generations(m,tok,96),'final_diagnostics':diag.evaluate(m,tok,96),'recovery_bit_exact':True,'promotion':'blocked','historical_admission':0}
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F35_NARRATIVE_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','fresh_holdout','baseline_order','final_order','baseline_generation','final_generation','final_diagnostics')}|{'order_baseline':baseorder['correct'],'order_final':finalorder['correct'],'generation':report['final_generation']['metrics']}),flush=True)
if __name__=='__main__':main()
