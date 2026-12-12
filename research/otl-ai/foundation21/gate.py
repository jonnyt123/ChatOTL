"""Independent learned evidence-sufficiency gate; freeze all span and LM weights.
Explicit passage/question segmentation, balanced binary loss, held-out templates.
Never interpret missing evidence as a statement about the outside world."""
import argparse,copy,json,pathlib,random,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation20'));sys.path.insert(0,str(ROOT/'foundation19'))
import span as p
import abstain as prev
from fresh21 import fresh
rc=p.rc;tc=p.tc;t=p.t
class Gate(p.Span):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.suff_embed=nn.Linear(192,96)
        self.suff_rnn=nn.GRU(96,64,batch_first=True,bidirectional=True)
        self.suff_match=nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Linear(128,64))
        self.suff_output=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
    def sufficient(self,x,split):
        valid=x!=tc.PAD;pos=torch.arange(x.shape[1],device=x.device)[None,:]
        e=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))
        with torch.no_grad():h=self.norm(self.blocks(e))
        z=self.suff_embed(torch.cat([e.detach(),h],-1))
        packed=nn.utils.rnn.pack_padded_sequence(z,valid.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        z,_=self.suff_rnn(packed);z,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1])
        evidence=(pos>0)&(pos<split[:,None])&valid
        question=(pos>=split[:,None])&valid&(x!=tc.SEP)
        scores=z@z.transpose(1,2)/128**.5
        attention=scores.masked_fill(~evidence[:,None,:],-torch.inf).softmax(-1)
        a=attention@z
        features=self.suff_match(torch.cat([z,a,(z-a).abs()],-1))
        avg=(features*question.unsqueeze(-1)).sum(1)/question.sum(1).clamp_min(1).unsqueeze(-1)
        mx=features.masked_fill(~question.unsqueeze(-1),-torch.inf).amax(1)
        return self.suff_output(torch.cat([avg,mx],-1)).squeeze(-1)
def freeze(m):
    for n,v in m.named_parameters():v.requires_grad_(n.startswith('suff_'))
def make(n,seed,group):
    rng=random.Random(seed);out=[];seen=set()
    names=['Sam','Tom','Lily','Ben','Jack','Anna','Lucy','Ella','Max','Sara','Jim','May','Tim','Rose','Kate','Leo'] if group==0 else ['Nora','Felix','Hazel','Mina','Ruth','Milo','Iris','Jules'] if group==1 else ['Ada','Nell','Hugo','Otis','Vera','Cleo','Jade','Theo']
    items=['book','ball','coin','cup','key','hat','spoon','pencil','apple','shoe','toy','box','bag','pen','stone','flower'] if group==0 else ['lantern','ribbon','shell','brush','bell','basket','scarf','ruler'] if group==1 else ['comb','flute','bead','fork','lamp','glove','sock','map']
    places=['garden','house','school','shop','room','park','kitchen','yard','bedroom','table','shelf','door'] if group==0 else ['attic','porch','cellar','barn','shed','hall'] if group==1 else ['dock','cave','beach','farm','gate','bridge']
    while len(out)<2*n:
        a,b,c=rng.sample(names,3);u,v=rng.sample(items,2);l,m=rng.sample(places,2);k=(len(out)//2)%4
        if group==0:
            passage=f'{a} carried the {u} to the {l}. {b} carried the {v} to the {m}.'
            q=f'What did {a} carry?' if k%2==0 else f'Where did {a} go?'
            neg=q.replace(a,c) if k<2 else (f'What did {a} buy?' if k==2 else f'Where did {a} sleep?')
        elif group==1:
            passage=f'{a} left the {u} near the {l}. {b} left the {v} near the {m}.'
            q=f'Which object was left by {a}?' if k%2==0 else f'Identify the location of the {u}.'
            neg=q.replace(a,c).replace(u,rng.choice([x for x in items if x not in (u,v)])) if k<2 else (f'Which object did {a} repair?' if k==2 else f'Identify the purchase price of the {u}.')
        else:
            passage=f'The {u} was brought to the {l} by {a}. The {v} was brought to the {m} by {b}.'
            q=f'Name the person who brought the {u}.' if k%2==0 else f'Give the destination of the {v}.'
            neg=q.replace(u,rng.choice([x for x in items if x not in (u,v)])).replace(v,rng.choice([x for x in items if x not in (u,v)])) if k<2 else (f'Name the person who broke the {u}.' if k==2 else f'Give the origin of the {v}.')
        answer=(u if k%2==0 else l) if group==0 else (u if k%2==0 else l) if group==1 else (a if k%2==0 else m)
        keys={(passage,q),(passage,neg)}
        if len(keys)!=2 or keys&seen:continue
        seen|=keys;out.extend([{'passage':passage,'question':q,'answer':answer,'sufficient':1,'kind':k},{'passage':passage,'question':neg,'answer':'','sufficient':0,'kind':k}])
    return out
def encode(tok,r):
    a=[tc.BOS]+tok.encode('Passage: '+r['passage']+'\n')
    b=tok.encode('Question: '+r['question']+'\nAnswer:')+[tc.SEP]
    if len(a+b)>96:return None
    return (a+b+[tc.PAD]*(96-len(a+b)),len(a),r['sufficient'])
def train(m,o,rows,rng,steps):
    m.train();losses=[]
    for i in range(steps):
        rr=[rng.choice(rows[k]) for k in (0,1) for _ in range(8)]
        x=torch.tensor([r[0] for r in rr]);s=torch.tensor([r[1] for r in rr]);y=torch.tensor([r[2] for r in rr],dtype=torch.float32)
        o.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(m.sufficient(x,s),y)
        assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step();losses.append(float(loss.detach()))
        if (i+1)%400==0:print('GATE_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'example_exposures':steps*16,'last400_loss':sum(losses[-400:])/min(400,len(losses))}
@torch.no_grad()
def evaluate(m,tok,rows):
    m.eval();result=[]
    for row in rows:
        r=encode(tok,row);assert r
        x,sp,y=r;score=float(m.sufficient(torch.tensor([x]),torch.tensor([sp])).sigmoid()[0])
        z=m.spans(torch.tensor([x])).flatten();z[0]=-torch.inf;j=int(z.argmax());a,b=divmod(j,96)
        result.append({**row,'score':score,'predicted_answer':tok.decode(x[a:b+1]).strip()})
    return result
def metrics(rows,th):
    pos=[r for r in rows if r['sufficient']];neg=[r for r in rows if not r['sufficient']]
    accepted=[r for r in rows if r['score']>=th];correct=sum(r['sufficient'] and r['predicted_answer']==r['answer'] for r in accepted)
    return {'answerable':len(pos),'unanswerable':len(neg),'accepted_answerable':sum(r['score']>=th for r in pos),'correct_abstentions':sum(r['score']<th for r in neg),'exact_accepted_answers':correct,'selective_accuracy':correct/max(1,len(accepted)),'coverage':len(accepted)/len(rows),'threshold':th}
def main():
    p1=argparse.ArgumentParser()
    for n in ('parent','out','source'):p1.add_argument(n,type=pathlib.Path)
    a=p1.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(210055);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=p.Span
    for root in (a.parent,a.source):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'span-step138640.pt');assert start==138640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'span-fp32.safetensors')));rc.verify_quant(old,a.parent/'span-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    training=make(12000,210056,0);cal=make(256,210057,1);test=make(512,210058,2)
    assert not {(v['passage'],v['question']) for v in training}&{(v['passage'],v['question']) for v in cal+test}
    rows={k:[z for v in training if v['sufficient']==k and (z:=encode(tok,v))] for k in (0,1)}
    assert min(map(len,rows.values()))>=11000
    m=Gate(old.vocab);o=tc.optimizer(m);dst=dict(m.named_parameters())
    with torch.no_grad():
        for n,v in old.named_parameters():dst[n].copy_(v);o.state[dst[n]]=copy.deepcopy(oo.state[v])
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
    freeze(m);tc.Model=Gate
    fset,meta=fresh(a.out.parent/'fresh',tok);base=tc.evaluate(old,*fset);assert tc.evaluate(m,*fset)==base
    source=t.read_jsonl(a.source/'source-heldout.jsonl');base_source=p.assess(old,tok,source)
    stages=[]
    for i,lr in enumerate((.001,.0005,.00025),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,rows,r,1000);step=start+1000*i;cp=a.out/f'gate-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for n,v in old.named_parameters():assert torch.equal(v,dst[n]) and tc.state_equal(oo.state[v],o.state[dst[n]])
    assert tc.evaluate(m,*fset)==base and p.assess(m,tok,source)==base_source
    cr=evaluate(m,tok,cal);th=max((metrics(cr,i/100) for i in range(5,96,5)),key=lambda d:d['accepted_answerable']/d['answerable']+d['correct_abstentions']/d['unanswerable'])['threshold']
    tr=evaluate(m,tok,test)
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    train(x,xo,rows,xr,8);train(y,yo,rows,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,rows,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'gate-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'gate-int8.safetensors');rc.verify_quant(m,a.out/'gate-int8.safetensors')
    report={'scope':'separate learned sufficiency classifier; synthetic domain-shift test, not open-domain abstention','parent_step':start,'selected_step':step,'updates':3000,'training_examples':sum(map(len,rows.values())),'stages':stages,'fresh_holdout':meta,'fresh_fp32':base,'unchanged_source_exact':base_source['exact'],'calibration':metrics(cr,th),'test':metrics(tr,th),'int8_test':metrics(evaluate(qm,tok,test),th),'test_cases':tr,'frozen_span_lm_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in training))
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':96,'layers':8,'width':96,'ff':768,'sufficiency_threshold':th},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F21_GATE_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','test_cases')}),flush=True)
if __name__=='__main__':main()
