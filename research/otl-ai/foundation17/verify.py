"""Audit actual checkpoints and independently compare all Foundation15 variants."""
import argparse,gzip,hashlib,json,pathlib,random,re,sys
import torch
from safetensors.torch import load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation16'));sys.path.insert(0,str(ROOT/'foundation15'));import depth,wideff,copy_ablation
from corpus17 import load as load_corpus
from fresh17 import fresh
from independent_eval import free_answer,norm,score
rc=depth.rc;tc=rc.tc;Base=depth.BaseModel
SPECS={
 'sustained':(96,Base,228640,'control1028'),
 'context':(192,Base,156640,'context192'),
 'wide':(96,wideff.WideFF,96640,'wideff'),
 'copy':(96,copy_ablation.CopyModel,81640,'model'),
 'control':(96,depth.DeepModel,81640,'model')}
def checks(root,m,o):
    for p in m.parameters():
        assert torch.isfinite(p).all()
        state=o.state[p]
        assert {'step','exp_avg','exp_avg_sq'}<=state.keys()
        assert state['exp_avg'].shape==p.shape==state['exp_avg_sq'].shape
        assert torch.isfinite(state['exp_avg']).all() and torch.isfinite(state['exp_avg_sq']).all()
        assert (state['exp_avg_sq']>=0).all() and state['step'].item()>0
    return {'parameter_tensors':len(list(m.parameters())),'optimizer_states':len(o.state),'parameters':sum(p.numel() for p in m.parameters()),'finite':True}
def order_pairs(rows):
    out=[]
    for r in rows:
        ss=re.split(r'(?<=[.!?])\s+',r['text'].replace('\n',' '))
        ss=[s.strip() for s in ss if len(s.split())>=4]
        if len(ss)<4 or ss[1]==ss[2]:continue
        a=' '.join(ss[:4]);b=' '.join([ss[0],ss[2],ss[1],ss[3]])
        out.append({'id':r['id'],'ordered':a,'swapped':b})
        if len(out)==64:break
    assert len(out)==64
    return out
@torch.no_grad()
def order_eval(m,tok,pairs):
    out=[]
    for p in pairs:
        vals=[]
        for k in ('ordered','swapped'):
            r=[{'text':p[k]}];docs=tc.encode(tok,r)
            z=tc.evaluate(m,docs,r);vals.append(z['nll']/z['targets'])
        out.append({'id':p['id'],'ordered_nll_per_token':vals[0],'swapped_nll_per_token':vals[1],'correct':vals[0]<vals[1]})
    return {'correct':sum(r['correct'] for r in out),'total':len(out),'cases':out}
def leakage(cases,roots):
    needles={c['id']:' '+norm(c['prompt'])+' ' for c in cases};counts={i:0 for i in needles};n=0
    for root in roots:
        mf=json.loads((root/'manifest.json').read_text())
        for s in mf['shards']:
            with gzip.open(root/s['file'],'rt',encoding='utf-8') as f:
                for l in f:
                    row=json.loads(l);text=' '+norm(row['text'])+' ';n+=1
                    for k,v in needles.items():
                        if v in text:counts[k]+=1
    assert n==499704
    return counts
def main():
    p=argparse.ArgumentParser()
    for n in ('inputs','out'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(160016);torch.use_deterministic_algorithms(True)
    prefix=a.inputs/'foundation13/corpus-output';ext=a.inputs/'foundation14/corpus-output';ledger=a.inputs/'foundation14/ledger-output'
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    tail=a.inputs/'foundation16/tail-output'
    docs,manifest=load_corpus(prefix,ext,ledger,tok,tail);del docs
    cases=json.loads((pathlib.Path(__file__).parent/'authored-cases.json').read_text())['cases']
    cases=[{**c,'id':'f17-'+str(c['id'])} for c in cases]
    cases += [{**c,'id':'f14-'+str(c['id'])} for c in json.loads((ROOT/'foundation14/independent-cases.json').read_text())['cases']]
    cases += [{**c,'id':'f16-'+str(c['id'])} for c in json.loads((ROOT/'foundation16/authored-cases.json').read_text())['cases']]
    counts=leakage(cases,(prefix,ext,tail))
    croot=a.inputs/'foundation16/sft-copy-output';oroot=a.inputs/'foundation16/sft-control-output'
    for name in ('instruction-train.jsonl','source-heldout.jsonl','source-heldout-pool-ids.txt'):
        assert rc.digest(croot/name)==rc.digest(oroot/name),name
    trainkeys={norm(json.loads(l)['prompt']) for l in (croot/'instruction-train.jsonl').read_text().splitlines()}
    assert len(trainkeys)==44000 and not trainkeys&{norm(c['prompt']) for c in cases}
    fset,meta=fresh(a.out.parent/'verify-fresh',tok);pairs=order_pairs(fset[1]);results={}
    for name,(context,model,step,stem) in SPECS.items():
        dest={'sustained':'trained-output','context':'context-output','wide':'wideff-output','copy':'sft-copy-output','control':'sft-control-output'}[name]
        root=a.inputs/'foundation16'/dest
        for line in (root/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
        tc.CONTEXT=context;tc.Model=model
        m,o,r,s=tc.load_checkpoint(root/f'{stem}-step{step}.pt');assert s==step
        assert tc.state_equal(m.state_dict(),load_file(str(root/f'{stem}-fp32.safetensors')))
        checked=checks(root,m,o);qm=rc.verify_quant(m,root/f'{stem}-int8.safetensors')
        # All language-loss/order comparisons use identical 96-token windows.
        tc.CONTEXT=96;fp=tc.evaluate(m,*fset);quant=tc.evaluate(qm,*fset)
        order=order_eval(m,tok,pairs);rows=[];metrics={}
        for c in cases:
            pred=free_answer(m,tok,c['prompt'],context);a1=score(m,tok,context,c['prompt'],' '+c['answer'].strip());a2=score(m,tok,context,c['prompt'],' '+c['foil'].strip())
            exact=norm(pred)==norm(c['answer']);clean=counts[c['id']]==0
            strict=pred.strip()==c['answer'].strip()
            rows.append({**c,'generated':pred,'normalized_exact':exact,'strict_exact':strict,'answer_score':a1,'foil_score':a2,'prompt_occurrences':counts[c['id']]})
            if clean:
                key=c['id'].split('-')[0]+'-'+c['kind'];d=metrics.setdefault(key,{'n':0,'exact':0,'strict':0,'choice':0})
                d['n']+=1;d['exact']+=exact;d['strict']+=strict;d['choice']+=a1>a2
        results[name]={'step':s,'context':context,'checks':checked,'fresh_fp32':fp,'fresh_int8_dequantized':quant,'order':order,'authored':metrics,'cases':rows}
        print('F17_VERIFIED_MODEL',json.dumps({k:v for k,v in results[name].items() if k not in ('cases','order')}|{'order':{'correct':order['correct'],'total':order['total']}}),flush=True)
    report={'corpus':manifest,'fresh_holdout':meta,'prompt_occurrences':counts,'order_pairs':pairs,'models':results,'matched_sft_data_checksums_equal':True,'promotion':'blocked','historical_admission':0}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(rc.digest(a.out/'benchmark.json')+'  benchmark.json\n')
    print('F17_VERIFICATION_RESULT',json.dumps({'models':list(results),'documents':manifest['documents'],'contaminated_prompts':sum(v>0 for v in counts.values()),'fresh_documents':len(fset[1])}),flush=True)
if __name__=='__main__':main()
