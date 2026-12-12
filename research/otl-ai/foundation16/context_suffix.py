"""Independent position-capacity experiment: exact 96->192 row extension.
Compare both models on identical 96-token windows and long-context suffixes.
"""
import argparse,copy,json,pathlib,random,sys,math
import torch
from safetensors.torch import save_file,load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation13'))
import resume_control as rc
tc=rc.tc
sys.path.insert(0,str(ROOT/'foundation14'))
import diagnostics as diag
sys.path.insert(0,str(ROOT/'foundation15'))
from corpus import load as load_corpus
from fresh_eval import fresh
def extend(old,oo):
    tc.CONTEXT=192
    new=tc.Model(old.vocab);no=tc.optimizer(new)
    for a,b in zip(no.param_groups,oo.param_groups):
        for k,v in b.items():
            if k!='params':a[k]=copy.deepcopy(v)
    oldp=dict(old.named_parameters());newp=dict(new.named_parameters())
    with torch.no_grad():
        for name,p in oldp.items():
            q=newp[name]
            if name=='pos.weight':
                q[:96].copy_(p);q[96:].copy_(p)
                assert torch.equal(q[:96],p)
            else:q.copy_(p);assert torch.equal(q,p)
            state={}
            for k,v in oo.state[p].items():
                if torch.is_tensor(v):
                    if name=='pos.weight' and v.shape==p.shape:
                        state[k]=torch.cat([v,torch.zeros_like(v)],0)
                        assert torch.equal(state[k][:96],v) and not state[k][96:].count_nonzero()
                    else:state[k]=v.clone();assert torch.equal(state[k],v)
                else:state[k]=copy.deepcopy(v)
            no.state[q]=state
        old.eval();new.eval();g=torch.Generator().manual_seed(14)
        delta=0.
        for n in (1,32,96):
            x=torch.randint(0,1028,(4,n),generator=g)
            delta=max(delta,float((old(x)-new(x)).abs().max()))
        assert delta<1e-6
        x=torch.randint(0,1028,(2,192),generator=g);y=x.clone();y[:,100:]=0
        assert torch.allclose(new(x)[:,:100],new(y)[:,:100],atol=1e-5,rtol=0)
    return new,no,{'old_position_rows_exact':96,'new_position_rows':96,'old_logits_max_delta':delta,'new_moments_zero':True,'causal_mask_passed':True}
def batch(docs,rng):
    data=[]
    length=192 if rng.random()<.5 else 96
    for _ in range(8):
        s=rng.choice(docs);start=rng.randrange(max(1,len(s)-length));a=list(s[start:start+length+1]);data.append(a+[tc.PAD]*(length+1-len(a)))
    a=torch.tensor(data,dtype=torch.long);y=a[:,1:].clone()
    if length==192:y[:,:96]=tc.PAD # supervise the extended-position suffix, not the already learned prefix
    return a[:,:-1],y
@torch.no_grad()
def suffix_eval(m,docs,context):
    # Same target positions for both models, only conditioning length changes.
    m.eval();nll=0.;n=0
    for s in docs:
        if len(s)<193:continue
        for end in range(192,min(len(s),768),48):
            x=torch.tensor([s[end-context:end]]);y=s[end]
            nll+=float(-torch.log_softmax(m(x)[0,-1],-1)[y]);n+=1
    assert n>0
    return {'targets':n,'nll':nll,'perplexity':math.exp(nll/n)}
def main():
    p=argparse.ArgumentParser();p.add_argument('parent',type=pathlib.Path);p.add_argument('corpus',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);p.add_argument('extension',type=pathlib.Path);p.add_argument('ledger',type=pathlib.Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(160192);torch.use_deterministic_algorithms(True)
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    old,oo,r,step=tc.load_checkpoint(a.parent/'control1028-step132640.pt');assert step==132640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'control1028-fp32.safetensors')))
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'context-valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    freshset,freshmeta=fresh(a.out.parent/'context-fresh',tok)
    baseline=rc.evaluate(old,sets);baseline_suffix=suffix_eval(old,sets[2][0],96);basefresh=tc.evaluate(old,*freshset);basefreshsuffix=suffix_eval(old,freshset[0],96)
    baseline_diagnostics=diag.evaluate(old,tok,96)
    m,o,migration=extend(old,oo)
    tc.save_checkpoint(a.out/'context192-migrated.pt',m,o,r,step)
    docs,manifest=load_corpus(a.corpus,a.extension,a.ledger,tok);tc.batch=batch
    stages=[];exposures=0
    for i,lr in enumerate((.0002,.00015,.0001,.00006)):
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,docs,r,6000,'context192-'+str(i));exposures+=tr['target_exposures']
        path=a.out/f'context192-step{step+(i+1)*6000}.pt';tc.save_checkpoint(path,m,o,r,step+(i+1)*6000)
        tc.CONTEXT=96;ev=tc.evaluate(m,*sets[1]);tc.CONTEXT=192
        stages.append({'checkpoint':path.name,'step':step+(i+1)*6000,'training':tr,'selection96':ev})
    best=min(stages,key=lambda s:s['selection96']['bits_per_utf8_byte'])
    m,o,r,selected=tc.load_checkpoint(a.out/best['checkpoint'])
    tc.CONTEXT=96;fixed=rc.evaluate(m,sets);fresh96=tc.evaluate(m,*freshset);tc.CONTEXT=192
    full=rc.evaluate(m,sets);fresh192=tc.evaluate(m,*freshset);freshsuffix96=suffix_eval(m,freshset[0],96);freshsuffix192=suffix_eval(m,freshset[0],192);suffix96=suffix_eval(m,sets[2][0],96);suffix192=suffix_eval(m,sets[2][0],192)
    assert baseline_suffix['targets']==suffix96['targets']==suffix192['targets']
    x,xo,xr,_=tc.load_checkpoint(a.out/best['checkpoint']);y,yo,yr,_=tc.load_checkpoint(a.out/best['checkpoint'])
    tc.train(x,xo,docs,xr,8,'uninterrupted');tc.train(y,yo,docs,yr,4,'interrupted-a')
    temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,selected+4)
    y,yo,yr,_=tc.load_checkpoint(temp);tc.train(y,yo,docs,yr,4,'interrupted-b')
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate();temp.unlink()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'context192-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'context192-int8.safetensors');rc.verify_quant(m,a.out/'context192-int8.safetensors')
    quant=rc.evaluate(qm,sets)
    final_diag=diag.evaluate(m,tok,192);gen=diag.generations(m,tok,192)
    report={'scope':'independent context experiment; not historical continuation','parent_commit':'87cba10888517f4a2b3f97b7d3609ced08b05dac','context':192,'parameters':sum(p.numel() for p in m.parameters()),'migration':migration,'prior_updates':step,'additional_updates':24000,'additional_target_exposures':exposures,'selected_step':selected,'selected_checkpoint':best['checkpoint'],'stages':stages,'baseline96':baseline,'final_fixed96':fixed,'final_context192':full,'final_int8_context192':quant,'baseline_suffix96':baseline_suffix,'final_suffix96':suffix96,'final_suffix192':suffix192,'baseline_diagnostics':baseline_diagnostics,'final_diagnostics':final_diag,'generation':gen,'recovery_bit_exact':True,'mixed_length_policy':'50% 96-token causal batches and 50% 192-token batches supervising last 96 targets; up to 768 targets per batch','fresh_holdout':freshmeta,'baseline_fresh96':basefresh,'baseline_fresh_suffix96':basefreshsuffix,'final_fresh96':fresh96,'final_fresh192':fresh192,'fresh_suffix96':freshsuffix96,'fresh_suffix192':freshsuffix192,'promotion':'blocked','historical_continuation_admitted_tokens':0}
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':192,'layers':2,'width':96,'heads':4,'ff':256,'tied_embedding':True},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('CONTEXT_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('generation','baseline_diagnostics','final_diagnostics','stages')}),flush=True)
    print('CONTEXT_DIAGNOSTICS',json.dumps({'baseline':baseline_diagnostics['metrics'],'final':final_diag['metrics'],'generation':gen['metrics']}),flush=True)
if __name__=='__main__':main()
