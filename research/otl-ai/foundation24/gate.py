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
from fresh24 import fresh
rc=p.rc;tc=p.tc;t=p.t
class Gate(p.Span):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.suff_embed=nn.Linear(192,96)
        self.suff_rnn=nn.GRU(96,64,batch_first=True,bidirectional=True)
        self.suff_match=nn.Sequential(nn.Linear(386,128),nn.GELU(),nn.Linear(128,64))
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
        exact=((x[:,:,None]==x[:,None,:])&evidence[:,None,:]).any(-1).float().unsqueeze(-1)
        sim=scores.masked_fill(~evidence[:,None,:],-torch.inf).amax(-1).unsqueeze(-1)
        features=self.suff_match(torch.cat([z,a,(z-a).abs(),exact,sim],-1))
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
        verb,other=rng.sample(('carried','washed','found','bought'),2)
        # The same question is used in both members; clause ordering and
        # subject positions cannot predict the label. Relation swaps preserve
        # the lexical inventory in the supported/unsupported evidence.
        if group==0:
            q=rng.choice([f'Which item was {verb} by {a}?',f'Name what {a} {verb}.',f'What object did {a} use when it was {verb}?'])
            template=rng.randrange(3)
        elif group==1:
            q=f'Identify the object that {a} {verb}.'
            template=3
        else:
            q=f'Give the item {a} {verb}.'
            template=4
        # Avoid semantically ambiguous wording in the third training template.
        if 'use when' in q:q=f'What thing was {verb} by {a}?'
        reverse=bool(rng.getrandbits(1))
        def render(A,V,U,B,W,X):
            if reverse:A,V,U,B,W,X=B,W,X,A,V,U
            if template==0:return f'{A} {V} the {U}. {B} {W} the {X}.'
            if template==1:return f'Yesterday {A} {V} a {U}; {B} {W} a {X}.'
            if template==2:return f'The {U} was {V} by {A}. The {X} was {W} by {B}.'
            if template==3:return f'First {A} {V} a {U}, then {B} {W} a {X}.'
            return f'At the {l}, {A} {V} the {U}; {B} {W} the {X}.'
        passage=render(a,verb,u,b,other,v)
        negpass=render(c,verb,u,b,other,v) if k<2 else render(a,other,u,b,verb,v)
        keys={(passage,q),(negpass,q)}
        if len(keys)!=2 or keys&seen:continue
        seen|=keys;out.extend([{'passage':passage,'question':q,'answer':u,'sufficient':1,'kind':k},{'passage':negpass,'question':q,'answer':'','sufficient':0,'kind':k}])
    return out
def encode(tok,r):
    a=[tc.BOS]+tok.encode('Passage: '+r['passage']+'\n')
    b=tok.encode('Question: '+r['question']+'\nAnswer:')+[tc.SEP]
    if len(a+b)>96:return None
    return (a+b+[tc.PAD]*(96-len(a+b)),len(a),r['sufficient'])
def train(m,o,rows,rng,steps):
    m.train();losses=[]
    for i in range(steps):
        pairs=[rng.choice(rows) for _ in range(8)];rr=[v for pair in pairs for v in pair]
        x=torch.tensor([r[0] for r in rr]);s=torch.tensor([r[1] for r in rr]);y=torch.tensor([r[2] for r in rr],dtype=torch.float32)
        o.zero_grad(set_to_none=True);z=m.sufficient(x,s);loss=F.binary_cross_entropy_with_logits(z,y)+.5*F.softplus(1.0-z[0::2]+z[1::2]).mean()
        assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step();losses.append(float(loss.detach()))
        if (i+1)%400==0:print('GATE_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'example_exposures':steps*16,'last400_loss':sum(losses[-400:])/min(400,len(losses))}
@torch.no_grad()
def evaluate(m,tok,rows):
    m.eval();result=[]
    for row in rows:
        r=encode(tok,row)
        if r is None:
            result.append({**row,'score':None,'predicted_answer':'','overflow':True});continue
        x,sp,y=r;score=float(m.sufficient(torch.tensor([x]),torch.tensor([sp])).sigmoid()[0])
        z=m.spans(torch.tensor([x])).flatten();z[0]=-torch.inf;j=int(z.argmax());a,b=divmod(j,96)
        result.append({**row,'overflow':False,'score':score,'predicted_answer':tok.decode(x[a:b+1]).strip()})
    return result
def metrics(rows,th):
    pos=[r for r in rows if r['sufficient']];neg=[r for r in rows if not r['sufficient']]
    accepted=[r for r in rows if not r['overflow'] and r['score']>=th];correct=sum(r['sufficient'] and r['predicted_answer']==r['answer'] for r in accepted)
    return {'balanced_accuracy':.5*(sum(not r['overflow'] and r['score']>=th for r in pos)/len(pos)+sum(not r['overflow'] and r['score']<th for r in neg)/len(neg)),'answerable':len(pos),'unanswerable':len(neg),'accepted_answerable':sum(not r['overflow'] and r['score']>=th for r in pos),'correct_abstentions':sum(not r['overflow'] and r['score']<th for r in neg),'exact_accepted_answers':correct,'selective_accuracy':correct/max(1,len(accepted)),'overflow_failures':sum(r['overflow'] for r in rows),'coverage':len(accepted)/len(rows),'threshold':th}
def main():
    p1=argparse.ArgumentParser()
    for n in ('parent','out','source'):p1.add_argument(n,type=pathlib.Path)
    a=p1.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(210055);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=Gate
    for root in (a.parent,a.source):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'gate-step141640.pt');assert start==141640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'gate-fp32.safetensors')));rc.verify_quant(old,a.parent/'gate-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    training=make(24000,240156,0);cal=make(256,240157,1);test=make(512,220158,2);fresh_test=make(512,240158,2)
    old_test_keys={(v['passage'],v['question']) for v in test}
    fresh_test=[v for i in range(0,len(fresh_test),2) if not any((x['passage'],x['question']) in old_test_keys for x in fresh_test[i:i+2]) for v in fresh_test[i:i+2]]
    assert len(fresh_test)>=900
    assert not {(v['passage'],v['question']) for v in training}&{(v['passage'],v['question']) for v in cal+test+fresh_test}
    rows=[]
    for i in range(0,len(training),2):
        a1,b1=training[i:i+2];assert a1['question']==b1['question'] and a1['sufficient']==1 and b1['sufficient']==0
        x,y=encode(tok,a1),encode(tok,b1)
        if x is not None and y is not None:rows.append((x,y))
    assert len(rows)>=20000
    m,o=old,oo;dst=dict(m.named_parameters());frozen={n:v.detach().clone() for n,v in m.named_parameters() if not n.startswith('suff_')};moments={n:copy.deepcopy(o.state[dst[n]]) for n in frozen}
    freeze(m);tc.Model=Gate
    fset,meta=fresh(a.out.parent/'fresh',tok);base=tc.evaluate(old,*fset);assert tc.evaluate(m,*fset)==base
    source=t.read_jsonl(a.source/'source-heldout.jsonl');base_source=p.assess(old,tok,source)
    oldth=json.loads((a.parent/'config.json').read_text())['sufficiency_threshold'];baseline=metrics(evaluate(m,tok,test),oldth);baseline_fresh=metrics(evaluate(m,tok,fresh_test),oldth)
    stages=[]
    for i,lr in enumerate((.0003,.00015,.000075),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,rows,r,1000);step=start+1000*i;cp=a.out/f'gate-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for n,v in frozen.items():assert torch.equal(v,dst[n]) and tc.state_equal(moments[n],o.state[dst[n]])
    assert tc.evaluate(m,*fset)==base and p.assess(m,tok,source)==base_source
    cr=evaluate(m,tok,cal);th=max((metrics(cr,i/100) for i in range(1,100)),key=lambda d:d['accepted_answerable']/d['answerable']+d['correct_abstentions']/d['unanswerable'])['threshold']
    tr=evaluate(m,tok,test)
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    train(x,xo,rows,xr,8);train(y,yo,rows,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,rows,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'gate-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'gate-int8.safetensors');rc.verify_quant(m,a.out/'gate-int8.safetensors')
    report={'scope':'paired ranking plus BCE continuation; original test and disjoint new fixtures using same held-out templates, not open-domain abstention','parent_step':start,'selected_step':step,'updates':3000,'training_examples':2*len(rows),'stages':stages,'fresh_holdout':meta,'fresh_fp32':base,'unchanged_source_exact':base_source['exact'],'baseline_test':baseline,'baseline_fresh_test':baseline_fresh,'fresh_test':metrics(evaluate(m,tok,fresh_test),th),'calibration':metrics(cr,th),'test':metrics(tr,th),'int8_test':metrics(evaluate(qm,tok,test),th),'test_cases':tr,'frozen_span_lm_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in training))
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':96,'layers':8,'width':96,'ff':768,'sufficiency_threshold':th},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F24_GATE_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','test_cases')}),flush=True)
if __name__=='__main__':main()
