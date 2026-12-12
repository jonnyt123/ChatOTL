"""Neural extractive span head: separate task from free-form LM generation.
Use supervision of contiguous token spans, not repeated token copying.
No answer matching at inference; learned joint start/end scores, constrained
to valid prompt spans. Non-extractive labels use explicit null output.
"""
import argparse,copy,json,pathlib,random,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation17'))
import tagged as t
from fresh19 import fresh
rc=t.rc;tc=t.tc
class Span(t.Wide):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.span_rnn=nn.GRU(192,96,batch_first=True,bidirectional=True)
        self.span_start=nn.Linear(192,96);self.span_end=nn.Linear(192,96)
        self.span_query=nn.Linear(192,192);self.span_bias=nn.Linear(192,2)
    def spans(self,x):
        # Separate bidirectional *input-only* head. Causal LM forward untouched.
        valid=x!=tc.PAD;idx=valid.sum(1)-1
        emb=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))
        with torch.no_grad():h=self.norm(self.blocks(emb))
        inp=torch.cat([emb.detach(),h],-1)
        pack=nn.utils.rnn.pack_padded_sequence(inp,valid.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        z,_=self.span_rnn(pack);z,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1])
        q=self.span_query(z[torch.arange(len(x)),idx]);a,b=q.chunk(2,-1)
        start=(self.span_start(z)*a[:,None,:]).sum(-1)/96**.5
        end=(self.span_end(z)*b[:,None,:]).sum(-1)/96**.5
        null=self.span_bias(z[torch.arange(len(x)),idx])
        start=start.clone();end=end.clone();start[:,0]=null[:,0];end[:,0]=null[:,1]
        pos=torch.arange(x.shape[1]);allowed=(pos[None,:]>=pos[:,None])&(pos[None,:]-pos[:,None]<18)&(pos[:,None]>0)
        allowed=allowed[None,:,:]&(pos[None,:,None]<idx[:,None,None])&(pos[None,None,:]<idx[:,None,None])
        allowed[:,0,0]=True
        return (start[:,:,None]+end[:,None,:]).masked_fill(~allowed,-torch.inf)
def freeze(m):
    for n,p in m.named_parameters():p.requires_grad_(n.startswith('span_'))
def encode(tok,row):
    x=[tc.BOS]+tok.encode(row['prompt'])+[tc.SEP]
    if len(x)>96:return None
    ids=x[1:-1];spans=set()
    answer=row['answer'].strip()
    # Only label literal contiguous token spans; no fuzzy answer matching.
    for variant in (answer,' '+answer):
        a=tok.encode(variant)
        if not 1<=len(a)<=18:continue
        for i in range(len(ids)-len(a)+1):
            if ids[i:i+len(a)]==a and tok.decode(ids[i:i+len(a)]).strip()==answer:spans.add((i+1,i+len(a)))
    # Non-extractive examples are null targets, not proof of no answer.
    return x+[tc.PAD]*(96-len(x)),sorted(spans) or [(0,0)]
def train(m,o,rows,rng,steps):
    m.train();losses=[];examples=0
    for i in range(steps):
        rr=[rng.choice(rows) for _ in range(16)];x=torch.tensor([a for a,b in rr])
        o.zero_grad(set_to_none=True);z=m.spans(x).flatten(1);log=z.log_softmax(-1)
        loss=torch.stack([-torch.logsumexp(log[j,torch.tensor([a*96+b for a,b in spans])],0) for j,(_,spans) in enumerate(rr)]).mean()
        assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step();losses.append(float(loss.detach()));examples+=len(rr)
        if (i+1)%400==0:print('SPAN_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'example_exposures':examples,'last400_loss':sum(losses[-400:])/min(400,len(losses))}
@torch.no_grad()
def assess(m,tok,rows):
    m.eval();out=[]
    for row in rows:
        r=encode(tok,row);pred='';confidence=0.
        if r:
            ids,spans=r;z=m.spans(torch.tensor([ids])).flatten();j=int(z.argmax());a,b=divmod(j,96)
            confidence=float(z.softmax(0)[j]);pred=tok.decode(ids[a:b+1]).strip() if a else ''
        else:spans=[]
        out.append({**row,'prediction':pred,'exact':pred==row['answer'].strip(),'normalized_exact':t.norm(pred)==t.norm(row['answer']),'extractive_label_available':bool(spans and spans!=[(0,0)]),'null_prediction':not pred,'confidence':confidence})
    return {'total':len(rows),'exact':sum(x['exact'] for x in out),'normalized_exact':sum(x['normalized_exact'] for x in out),'extractive_eligible':sum(x['extractive_label_available'] for x in out),'null_predictions':sum(x['null_prediction'] for x in out),'cases':out}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','out','instructions','source'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(190055);torch.use_deterministic_algorithms(True)
    tc.CONTEXT=96;tc.Model=t.Wide
    for root in (a.parent,a.instructions,a.source):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'model-step132640.pt');assert start==132640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'model-fp32.safetensors')))
    rc.verify_quant(old,a.parent/'model-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prior=t.read_jsonl(a.instructions/'instruction-train.jsonl');assert len(prior)==67664
    tests={'old_nonce':t.read_jsonl(a.instructions/'nonce-heldout.jsonl'),'source':t.read_jsonl(a.source/'source-heldout.jsonl'),'fresh_nonce':t.nonce_cases(128,190062,True)}
    for phase in (14,16,17):
        path=ROOT/f'foundation{phase}'/('independent-cases.json' if phase==14 else 'authored-cases.json')
        tests[f'authored{phase}']=json.loads(path.read_text())['cases']
    blocked={t.norm(x['prompt']) for v in tests.values() for x in v};answers={x['answer'] for x in tests['old_nonce']+tests['fresh_nonce']}
    seen=set();training=[];rows=[]
    for x in prior+t.nonce_cases(16000,190061):
        key=t.norm(x['prompt'])
        if key in seen or key in blocked or x['answer'] in answers:continue
        z=encode(tok,x)
        if z is None:continue
        seen.add(key);training.append(x);rows.append(z)
    assert len(rows)>60000 and not seen&blocked
    m=Span(old.vocab);o=tc.optimizer(m);dst=dict(m.named_parameters())
    with torch.no_grad():
        for n,v in old.named_parameters():dst[n].copy_(v);o.state[dst[n]]=copy.deepcopy(oo.state[v])
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
    freeze(m);tc.Model=Span
    fset,meta=fresh(a.out.parent/'fresh',tok);baseline=tc.evaluate(old,*fset);assert tc.evaluate(m,*fset)==baseline
    stages=[]
    for i,lr in enumerate((.001,.0005,.00025),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,rows,r,2000);step=start+i*2000;cp=a.out/f'span-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for n,v in old.named_parameters():assert torch.equal(v,dst[n]) and tc.state_equal(oo.state[v],o.state[dst[n]])
    final=tc.evaluate(m,*fset);assert final==baseline
    out={k:assess(m,tok,v) for k,v in tests.items()}
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    train(x,xo,rows,xr,8);train(y,yo,rows,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,rows,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'span-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'span-int8.safetensors');rc.verify_quant(m,a.out/'span-int8.safetensors')
    qout={k:assess(qm,tok,v) for k,v in tests.items()}
    (a.out/'instruction-train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in training))
    (a.out/'fresh-nonce.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in tests['fresh_nonce']))
    report={'scope':'learned extractive span selection, NOT free-form instruction generation','parent_step':start,'selected_step':step,'updates':6000,'training_examples':len(rows),'extractive_training_examples':sum(s!=[(0,0)] for _,s in rows),'stages':stages,'fresh_holdout':meta,'baseline_fresh':baseline,'final_fresh':final,'int8_fresh':tc.evaluate(qm,*fset),'tests':out,'int8_tests':qout,'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':96,'layers':8,'width':96,'ff':768,'head':'bidirectional input-only span classifier'},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F19_SPAN_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','tests','int8_tests')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
