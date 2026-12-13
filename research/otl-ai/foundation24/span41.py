"""Task-balanced identifier scoring residual on immutable BoundedSpan.
Original span and byte methods remain available; new interface is experimental.
"""
import copy,json,pathlib,random,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from span39 import BoundedSpan,span_row,batches,span_assess,novel as prior_novel,tc,rc,t,M,N,BOS,EOS,PAD
class BalancedSpan(BoundedSpan):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.balance_query=nn.Linear(384,64)
        self.balance_start=nn.Linear(192,64)
        self.balance_end=nn.Linear(192,64)
        self.balance_score=nn.Sequential(nn.Linear(195,96),nn.GELU(),nn.Linear(96,1))
        self.balance_out=nn.Linear(64,1,bias=False)
        nn.init.zeros_(self.balance_out.weight)
        nn.init.zeros_(self.balance_score[-1].weight);nn.init.zeros_(self.balance_score[-1].bias)
    def original_spans(self,x):
        return super().spans(x)
    def spans(self,x):
        with torch.no_grad():
            base=self.original_spans(x);z,valid,_=self.byte_encode(x)
        B,T,L=base.shape;length=valid.sum(1)
        final=z[torch.arange(B),length-1];pool=(z*valid[:,:,None]).sum(1)/length[:,None]
        q=self.balance_query(torch.cat((final,pool),-1))[:,None,None,:]
        idx=(torch.arange(T)[:,None]+torch.arange(L)[None,:]).clamp(max=T-1)
        a=self.balance_start(z)[:,:,None,:];b=self.balance_end(z)[:,idx,:]
        joint=self.balance_out(torch.tanh(q+a+b)).squeeze(-1)
        # Coordinates are features, not an answer rule; every eligible run is scored.
        pos=torch.arange(T)[None,:,None]/length[:,None,None]
        size=(torch.arange(L)[None,None,:]+1)/L
        relative=(idx[None,:,:]+1)/length[:,None,None]
        extra=torch.stack((pos.expand(B,T,L),size.expand(B,T,L),relative.expand(B,T,L)),-1)
        score=self.balance_score(torch.cat((z[:,:,None,:].expand(B,T,L,192),extra),-1)).squeeze(-1)
        return base+joint+score

def freeze(m):
    for k,v in m.named_parameters():v.requires_grad_(k.startswith('balance_'))

def fixtures(n,seed,held):
    r=random.Random(seed);rows=[];seen=set()
    def code():return ''.join(r.choice('abcdefghijklmnopqrstuvwxyz0123456789') for _ in range(r.randrange(5,13)))
    while len(rows)<n:
        vals=[code() for _ in range(3)]
        if len(set(vals))<3:continue
        a,b,c=vals;j=r.randrange(3);k=len(rows)%4
        sep=r.choice((' / ','; ', ', ', ' | '));ls=sep.join(vals)
        l,h=r.choice((('(',')'),('[',']'),('<','>'),('{','}'),('"','"')))
        if held:
            forms=[(f'Which exact code is enclosed by the marks {l}{a}{h}?',a),
                   (f'Here are three codes: {ls}. Report the one in place {j+1}.',vals[j]),
                   (f'Code D is {a}; E is {b}; F is {c}. Give the value attached to {["D","E","F"][j]}.',vals[j]),
                   (r.choice([f'Three codes follow: {ls}. Which comes between the other two?',f'From this ordered trio {l}{ls}{h}, return the code that is neither first nor last.']),b)]
        else:
            forms=[(f'Copy the identifier inside {l}{a}{h}, excluding the marks.',a),
                   (f'The list reads {ls}. Output the value in position {j+1}.',vals[j]),
                   (f'A corresponds to {a}; B corresponds to {b}; C corresponds to {c}. Retrieve {["A","B","C"][j]}.',vals[j]),
                   (r.choice([f'Extract the middle code from {l}{ls}{h}.',f'The codes in order are {ls}. Return the second code only.',f'Among {ls}, give the central identifier.',f'Choose the code between the first and last: {ls}.',f'List {l}{ls}{h}. Copy its center value.']),b)]
        p,ans=forms[k];p+='\nAnswer:'
        if p in seen:continue
        seen.add(p);rows.append({'prompt':p,'answer':ans,'kind':'span41','task':k})
    return rows

def train(m,o,groups,r,steps):
    m.train();correct=[0]*4;targets=[0]*4;losses=[]
    for i in range(steps):
        rows=[r.choice(groups[k]) for k in range(4) for _ in range(4)]
        x,a,b=batches(rows);o.zero_grad(set_to_none=True)
        score=m.spans(x).flatten(1);y=a*(M-1)+b
        loss=F.cross_entropy(score,y);assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        for k in range(4):
            correct[k]+=int((score.argmax(1)[k*4:k*4+4]==y[k*4:k*4+4]).sum());targets[k]+=4
        losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F41_SPAN_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'span_targets':sum(targets),'by_task_targets':targets,'by_task_correct':correct,'last_loss':sum(losses[-400:])/min(400,len(losses))}

def verify(root):
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h

def main():
    parent,older,original,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(410071);torch.use_deterministic_algorithms(True);tc.CONTEXT=96
    for d in (parent,older,original):verify(d)
    tc.Model=BoundedSpan;old,oo,r,start=tc.load_checkpoint(parent/'byte-step166640.pt');assert start==166640
    assert tc.state_equal(old.state_dict(),load_file(str(parent/'byte-fp32.safetensors')));rc.verify_quant(old,parent/'byte-int8.safetensors')
    report=json.loads((parent/'benchmark.json').read_text());tests={k:v['cases'] for k,v in report['span_tests'].items()}
    prior=t.read_jsonl(original/'training.jsonl')+t.read_jsonl(older/'new-training.jsonl')+t.read_jsonl(parent/'new-training.jsonl')
    blocked={t.norm(v['prompt']) for rr in tests.values() for v in rr};used={t.norm(v['prompt']) for v in prior};known_answers={v['answer'] for v in prior}
    held=[]
    for v in fixtures(4096,410074,True):
        if t.norm(v['prompt']) in used|blocked or v['answer'] in known_answers or span_row(v) is None:continue
        blocked.add(t.norm(v['prompt']));held.append(v)
        if len(held)==1024:break
    assert len(held)==1024;tests['fresh41']=held
    test_answers={v['answer'] for rr in tests.values() for v in rr};raw=[];groups=[[] for _ in range(4)]
    for v in prior+fixtures(24000,410073,False):
        k=v.get('task');z=span_row(v);key=t.norm(v['prompt'])
        if k not in range(4) or z is None or key in blocked or v['answer'] in test_answers:continue
        groups[k].append(z);raw.append(v);used.add(key)
    assert min(map(len,groups))>=1000
    training_answers={v['answer'] for v in raw};select=[]
    for v in fixtures(4096,410075,False):
        if t.norm(v['prompt']) in used|blocked or v['answer'] in test_answers|training_answers or span_row(v) is None:continue
        select.append(v)
        if len(select)==512:break
    assert len(select)==512
    m=BalancedSpan(old.vocab);o=tc.optimizer(m);dst=dict(m.named_parameters())
    with torch.no_grad():
        for k,v in old.named_parameters():dst[k].copy_(v);o.state[dst[k]]=copy.deepcopy(oo.state[v])
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        probe=torch.tensor([[BOS]+list(b'Copy this code: [abc].')+[EOS]])
        assert torch.equal(m.spans(probe),old.spans(probe))
    tc.Model=BalancedSpan;freeze(m);frozen={k:v.clone() for k,v in dst.items() if not v.requires_grad};moments={k:copy.deepcopy(o.state[dst[k]]) for k in frozen}
    base={k:span_assess(old,v) for k,v in tests.items()};selbase=span_assess(old,select);stages=[]
    for i,lr in enumerate((.0005,.0002,.0001),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,groups,r,2000);step=start+i*2000;cp=out/f'byte-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);sel=span_assess(m,select)
        stages.append({'step':step,'training':tr,'selection':{k:v for k,v in sel.items() if k!='cases'},'checkpoint':cp.name})
    def rank(v):
        s=v['selection']['by_task'];return (min(d['exact']/max(1,d['total']) for d in s.values()),v['selection']['exact'],-v['step'])
    eligible=[v for v in stages if v['selection']['by_task']['0']['exact']>=selbase['by_task']['0']['exact']]
    best=max(eligible or stages,key=rank);cp=out/best['checkpoint'];m,o,r,step=tc.load_checkpoint(cp);freeze(m);dst=dict(m.named_parameters())
    for k,v in frozen.items():assert torch.equal(v,dst[k]) and tc.state_equal(moments[k],o.state[dst[k]])
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y);train(x,xo,groups,xr,8);train(y,yo,groups,yr,4);tmp=out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,groups,yr,4);tmp.unlink();assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(out/'byte-fp32.safetensors'));qm=tc.quantize(m,out/'byte-int8.safetensors');rc.verify_quant(m,out/'byte-int8.safetensors')
    result={'scope':'separate balanced residual on frozen bounded span, original interface still available, ASCII identifiers only','actual_updates':6000,'parent_step':start,'selected_step':step,'training_group_sizes':list(map(len,groups)),'selection_baseline':{k:v for k,v in selbase.items() if k!='cases'},'selection_direct_gate_passed':bool(eligible),'stages':stages,'baseline':base,'tests':{k:span_assess(m,v) for k,v in tests.items()},'int8':{k:span_assess(qm,v) for k,v in tests.items()},'frozen_parent_and_moments_exact':True,'migration_delta':0,'recovery_bit_exact':True,'promotion':'blocked'}
    (out/'training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in raw));(out/'selection.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in select))
    (out/'config.json').write_text(json.dumps(json.loads((parent/'config.json').read_text())|{'byte_architecture':'BalancedSpan'},indent=2)+'\n');(out/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F41_SPAN_RESULT',json.dumps({k:v for k,v in result.items() if k not in ('baseline','tests','int8')}|{k:{n:{a:b for a,b in v.items() if a!='cases'} for n,v in result[k].items()} for k in ('baseline','tests','int8')}),flush=True)
if __name__=='__main__':main()
