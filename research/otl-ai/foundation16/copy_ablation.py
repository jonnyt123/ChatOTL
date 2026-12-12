"""Evidence-grounded narrative instruction examples plus controlled neural-copy ablation.
Original model training, not rule-based answer generation at inference.
"""
import argparse,copy,hashlib,json,pathlib,random,re,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation15'));import depth,instruction
from corpus import load as load_corpus
from fresh_eval import fresh,segments
from independent_eval import free_answer,norm
rc=depth.rc;tc=rc.tc;Deep=depth.DeepModel
class CopyModel(Deep):
    def __init__(self,vocab):
        super().__init__(vocab);self.copy_q=nn.Linear(96,48,bias=False);self.copy_k=nn.Linear(96,48,bias=False);self.copy_gate=nn.Linear(96,1)
        self.copy_q.apply(self.init);self.copy_k.apply(self.init)
        nn.init.zeros_(self.copy_gate.weight);nn.init.constant_(self.copy_gate.bias,-7.)
    def forward(self,x):
        emb=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))
        h=self.norm(self.blocks(emb))
        lm=F.linear(h,self.embed.weight).log_softmax(-1)
        z=self.copy_q(h)@self.copy_k(emb).transpose(-1,-2)/(48**.5)
        mask=torch.ones((x.shape[1],x.shape[1]),device=x.device,dtype=torch.bool).tril()
        z=z.masked_fill(~mask,-torch.inf)
        # BOS is allowed as attention fallback; special tokens are never output by decoding except EOS.
        att=z.softmax(-1)
        cp=torch.zeros_like(lm).scatter_add(2,x[:,None,:].expand(-1,x.shape[1],-1),att)
        gate=self.copy_gate(h)
        return torch.logaddexp(lm+F.logsigmoid(-gate),cp.clamp_min(1e-30).log()+F.logsigmoid(gate))
def migrate(old,oo):
    m=CopyModel(old.vocab);o=tc.optimizer(m)
    with torch.no_grad():
        new=dict(m.named_parameters())
        for k,p in old.named_parameters():
            q=new[k];q.copy_(p);o.state[q]=copy.deepcopy(oo.state[p])
            assert torch.equal(q,p) and tc.state_equal(o.state[q],oo.state[p])
        for g,prev in zip(o.param_groups,oo.param_groups):
            for k,v in prev.items():
                if k!='params':g[k]=copy.deepcopy(v)
        old.eval();m.eval();g=torch.Generator().manual_seed(160055)
        x=torch.randint(0,1028,(4,96),generator=g);z=m(x);v=old(x).softmax(-1)
        tv=float((z.exp()-v).abs().sum(-1).max()/2)
        assert tv<.001 and torch.allclose(z.exp().sum(-1),torch.ones_like(z[...,0]),atol=1e-5)
        y=x.clone();y[:,64:]=0
        assert torch.allclose(m(y)[:,:64],z[:,:64],atol=2e-5,rtol=0)
    return m,o,{'old_parameters_preserved':True,'old_optimizer_states_preserved':True,'initial_max_total_variation':tv,'causal_mask_passed':True,'new_copy_parameters':sum(p.numel() for p in m.parameters())-sum(p.numel() for p in old.parameters())}
def source_cases(stories,tok,limit,held=False):
    rng=random.Random(16057 if held else 16056);order=list(range(len(stories)));rng.shuffle(order)
    cases=[];seen=set();kinds=['speaker','destination','event','neighbor']
    pattern={
      'speaker':re.compile(r'\b([A-Z][a-z]{2,}) said\b'),
      'destination':re.compile(r'\b([A-Z][a-z]{2,}) (?:went|walked|ran|hurried) (?:to|into) the ([a-z]{3,12})(?=[,.!?]|\s+(?:and|to|with|where|when)\b)'),
      'event':re.compile(r'\b([A-Z][a-z]{2,}) (found|lost|opened|closed|picked up|dropped|held) (?:a|an|the) ([a-z]{3,12})(?=[,.!?]|\s+(?:and|to|with|on|in|at|but|when)\b)')}
    counts={k:0 for k in kinds}
    for idx in order:
        story=stories[idx]
        if isinstance(story,dict):text=story['text'];source=story['id']
        else:text=tok.decode(list(story[1:-1]));source=idx
        h=hashlib.sha256(text.encode()).hexdigest()
        sentences=[s.strip() for s in re.split(r'(?<=[.!?])\s+',text.replace('\n',' ')) if 5<=len(s.split())<=24]
        rng.shuffle(sentences)
        for sentence in sentences[:5]:
            # Pick an underrepresented relation; all labels are literal evidence spans.
            for kind in sorted(kinds,key=lambda k:counts[k]):
                if counts[kind]>=limit//4:continue
                if kind=='neighbor':
                    w=re.findall(r"[A-Za-z]{2,}",sentence)
                    choices=[i for i in range(1,len(w)) if sum(x.lower()==w[i-1].lower() for x in w)==1 and w[i].lower()!=w[i-1].lower()]
                    if not choices:continue
                    i=rng.choice(choices);answer=w[i]
                    q=(f'Which term immediately follows "{w[i-1]}"?' if held else rng.choice([f'Find the word after {w[i-1]}.',f'What comes next after "{w[i-1]}" in the text?',f'Give the following word: {w[i-1]}.']))
                else:
                    hits=list(pattern[kind].finditer(sentence))
                    if len(hits)!=1:continue
                    m=hits[0];name=m[1]
                    if kind=='speaker':
                        answer=name;q='Identify the person speaking.' if held else rng.choice(['Who said this?','Give the speaker name.','Name the person who spoke.'])
                    elif kind=='destination':
                        answer=m[2];q=f'Identify the destination reached by {name}.' if held else rng.choice([f'Where did {name} go?',f'Name the place {name} went to.',f'What place is the destination for {name}?'])
                    else:
                        answer=m[3];verb=m[2];base={'found':'find','lost':'lose','opened':'open','closed':'close','picked up':'pick up','dropped':'drop','held':'hold'}[verb];q=f'Identify the object involved when {name} {verb} something.' if held else rng.choice([f'What did {name} {base}?',f'Give the object in the action: {name} {verb}.',f'Name the thing that {name} {verb}.'])
                prompt=(f'Passage: {sentence}\nQuestion: {q}\nAnswer:' if held else rng.choice([f'Read: {sentence}\n{q}\nAnswer:',f'Text: {sentence}\nQuestion: {q}\nAnswer:',f'{sentence}\n{q}\nAnswer:']))
                key=norm(prompt)
                if key in seen or len(tok.encode(prompt))+len(tok.encode(' '+answer))+2>97:continue
                seen.add(key);counts[kind]+=1
                cases.append({'kind':kind,'prompt':prompt,'answer':answer,'source_index':source,'source_text_sha256':h})
                break
            if len(cases)==limit:return cases
    raise RuntimeError(f'insufficient source-derived cases {counts}')
def read_jsonl(p):return [json.loads(l) for l in p.read_text().splitlines()]
def train(m,o,docs,rows,rng,steps):
    m.train();sl=il=0.;st=it=0
    for i in range(steps):
        x,y=instruction.batch(docs,rows,rng);o.zero_grad(set_to_none=True);z=m(x)
        a=F.cross_entropy(z[:4].reshape(-1,1028),y[:4].reshape(-1),ignore_index=tc.PAD)
        b=F.cross_entropy(z[4:].reshape(-1,1028),y[4:].reshape(-1),ignore_index=tc.PAD)
        loss=.65*a+.35*b;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        sl+=float(a.detach());il+=float(b.detach());st+=int((y[:4]!=tc.PAD).sum());it+=int((y[4:]!=tc.PAD).sum())
        if (i+1)%400==0:print('COPY_TRAIN',i+1,sl/(i+1),il/(i+1),flush=True)
    return {'updates':steps,'story_targets':st,'response_targets':it,'mean_story_loss':sl/steps,'mean_response_loss':il/steps}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger','instructions'):p.add_argument(n,type=pathlib.Path)
    p.add_argument('--mode',choices=['copy','control'],required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(16055);torch.use_deterministic_algorithms(True);tc.Model=Deep
    for root in (a.parent,a.instructions):
        for line in (root/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'depth8-step72640.pt');assert start==72640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'depth8-fp32.safetensors')))
    rc.verify_quant(m,a.parent/'depth8-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    docs,manifest=load_corpus(a.prefix,a.extension,a.ledger,tok)
    sets=rc.validation(a.out.parent/'copy-valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    fset,meta=fresh(a.out.parent/'copy-fresh',tok)
    reject=set(meta['validation_reject_ids'])|set(meta['selected_ids'])
    pool=[{'id':i,'text':part.decode('utf-8').strip()} for i,part in segments(a.out.parent/'copy-fresh'/'valid.txt') if i>=1024 and i not in reject and part.strip()]
    pool=random.Random(160057).sample(pool,4096)
    (a.out/'source-heldout-pool-ids.txt').write_text(''.join(f"{r['id']}\n" for r in sorted(pool,key=lambda r:r['id'])))
    storytrain=source_cases(docs,tok,12000);storytest=source_cases(pool,tok,128,True)
    assert len(storytest)==128 and len({r['kind'] for r in storytest})==4
    print('SOURCE_QA_COUNTS',len(storytrain),len(storytest),flush=True)
    prior=read_jsonl(a.instructions/'instruction-train.jsonl')
    authored=json.loads((ROOT/'foundation16/authored-cases.json').read_text())['cases']+json.loads((ROOT/'foundation14/independent-cases.json').read_text())['cases']
    tests={'new_lexical':read_jsonl(a.instructions/'instruction-heldout.jsonl'),'shared_lexical':read_jsonl(a.instructions/'instruction-shared-vocab-heldout.jsonl'),'authored':authored,'source_heldout':storytest}
    forbidden={norm(c['prompt']) for rr in tests.values() for c in rr}
    training=[];seen=set()
    for row in prior+storytrain:
        key=norm(row['prompt'])
        if key in seen or key in forbidden:continue
        training.append(row);seen.add(key)
    assert len(training)>=43000 and not seen&forbidden
    rows=instruction.make_rows(tok,training);assert len(rows)==len(training)
    (a.out/'instruction-train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in training))
    (a.out/'source-heldout.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in storytest))
    baseline=rc.evaluate(m,sets);basefresh=tc.evaluate(m,*fset)
    base={k:instruction.assess(m,tok,rr) for k,rr in tests.items()}
    migration=None
    if a.mode=='copy':m,o,migration=migrate(m,o);tc.Model=CopyModel
    stages=[]
    for i,lr in enumerate((.00025,.00015,.00008),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,docs,rows,r,3000);step=start+3000*i
        cp=a.out/f'model-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        stages.append({'step':step,'checkpoint':cp.name,'training':tr,'selection_story':tc.evaluate(m,*sets[1])})
        print('COPY_STAGE',json.dumps(stages[-1]),flush=True)
    best=a.out/stages[-1]['checkpoint'];m,o,r,step=tc.load_checkpoint(best)
    final=rc.evaluate(m,sets);finalfresh=tc.evaluate(m,*fset);finaltests={k:instruction.assess(m,tok,rr) for k,rr in tests.items()}
    x,xo,xr,_=tc.load_checkpoint(best);y,yo,yr,_=tc.load_checkpoint(best)
    train(x,xo,docs,rows,xr,8);train(y,yo,docs,rows,yr,4);temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);train(y,yo,docs,rows,yr,4);temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'model-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'model-int8.safetensors');rc.verify_quant(m,a.out/'model-int8.safetensors')
    qfresh=tc.evaluate(qm,*fset);qtests={k:instruction.assess(qm,tok,rr) for k,rr in tests.items()}
    report={'mode':a.mode,'parent_step':start,'selected_step':step,'selected_checkpoint':best.name,'updates':9000,'parameters':sum(p.numel() for p in m.parameters()),'migration':migration,'corpus':manifest,'instruction_examples':len(training),'source_examples':len(storytrain),'stages':stages,'baseline_story':baseline,'final_story':final,'fresh_holdout':meta,'baseline_fresh':basefresh,'final_fresh':finalfresh,'int8_fresh':qfresh,'baseline_tests':base,'final_tests':finaltests,'int8_tests':qtests,'recovery_bit_exact':True,'promotion':'blocked','historical_admission':0}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':96,'layers':8,'width':96,'ff':256,'heads':4,'neural_copy':a.mode=='copy'},indent=2)+'\n')
    (a.out/'ATTRIBUTION.txt').write_text('Original instruction question construction from audited TinyStories CDLA-Sharing-1.0 source, plus separately qualified Foundation15 original synthetic instructions. Source indices refer to ordered concatenation of the pinned corpus manifests for training and official validation raw IDs for testing. See corpus attribution and license. No external instruction dataset.\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('COPY_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','fresh_holdout','baseline_tests','final_tests','int8_tests')}|{k:{n:{'exact':v['exact'],'total':v['total'],'metrics':v['metrics']} for n,v in report[k].items()} for k in ('baseline_tests','final_tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
