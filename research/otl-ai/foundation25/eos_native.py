"""Held-out EOS calibration and actual autoregressive native CPU inference.
Choose a fixed EOS logit offset on the old selection split only. No retraining,
no claim of semantic coherence from EOS alone."""
import argparse,json,math,pathlib,random,statistics,sys,time
import torch
from torch import nn
from torch.ao.quantization import quantize_dynamic,per_channel_dynamic_qconfig
from safetensors.torch import load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation16'));sys.path.insert(0,str(ROOT/'foundation15'))
import depth,wideff
from fresh25 import fresh
rc=depth.rc;tc=rc.tc
@torch.no_grad()
def samples(m,docs,seed):
    rng=random.Random(seed);out=[]
    for s in docs:
        if len(s)<194:continue
        a=list(s);assert a[-1]==tc.EOS
        # Two interior points, one selected near ending without using EOS.
        for k,label,kind in [(len(a)-1,1,'end'),(rng.randrange(96,len(a)-1),0,'internal'),(rng.randrange(max(96,len(a)-97),len(a)-1),0,'near_end')]:
            z=m(torch.tensor([a[k-96:k]]))[0,-1];other=z.clone();other[tc.EOS]=-torch.inf
            margin=float(z[tc.EOS]-other.logsumexp(0))
            out.append({'label':label,'kind':kind,'margin':margin})
    assert out
    return out
def metrics(rows,bias):
    groups={k:[r for r in rows if r['kind']==k] for k in ('end','internal','near_end')}
    result={}
    for k,rr in groups.items():
        prob=[1/(1+math.exp(-max(-60,min(60,r['margin']+bias)))) for r in rr]
        result[k]={'count':len(rr),'mean_probability':sum(prob)/len(rr),'positive_over_half':sum(v>.5 for v in prob),'mean_nll':sum(-math.log(max(1e-15,v if r['label'] else 1-v)) for v,r in zip(prob,rr))/len(rr)}
    result['balanced_accuracy']=.5*(result['end']['positive_over_half']/len(groups['end'])+1-(result['internal']['positive_over_half']+result['near_end']['positive_over_half'])/(len(groups['internal'])+len(groups['near_end'])))
    return result
@torch.no_grad()
def generate(m,ids,bias,limit=96,stop=True):
    ids=list(ids);out=[]
    for _ in range(limit):
        z=m(torch.tensor([ids[-96:]]))[0,-1].clone();z[[tc.PAD,tc.BOS,tc.SEP]]=-torch.inf;z[tc.EOS]+=bias
        if not stop:z[tc.EOS]=-torch.inf
        k=int(z.argmax())
        if k==tc.EOS:return out,True
        ids.append(k);out.append(k)
    return out,False
def main():
    p=argparse.ArgumentParser();p.add_argument('parent',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(250081);torch.use_deterministic_algorithms(True);tc.Model=wideff.WideFF;tc.CONTEXT=96
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    m,o,r,step=tc.load_checkpoint(a.parent/'model-step222640.pt');assert step==222640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'model-fp32.safetensors')));rc.verify_quant(m,a.parent/'model-int8.safetensors');m.eval()
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    fset,meta=fresh(a.out.parent/'fresh',tok)
    cal=samples(m,sets[1][0],250082);test=samples(m,fset[0],250083)
    candidates=[i/4 for i in range(-24,9)]
    # Prefer lowest aggregate error; tie toward no change.
    bias=max(candidates,key=lambda b:(metrics(cal,b)['balanced_accuracy'],-abs(b)))
    torch.backends.quantized.engine='x86'
    spec={n:per_channel_dynamic_qconfig for n,v in m.named_modules() if isinstance(v,nn.Linear) and '.ff.' in n}
    q=quantize_dynamic(m,spec,inplace=False).eval()
    file=a.out/'ending-native-int8.pt';torch.save(q.state_dict(),file)
    reload=quantize_dynamic(tc.Model(1028).eval(),spec,inplace=False);reload.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    xx=torch.tensor([list(fset[0][0][:96])])
    with torch.no_grad():
        assert torch.equal(q(xx),reload(xx))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:reload(xx)
    assert any('quantized::linear_dynamic' in x.key for x in prof.key_averages())
    qtest=samples(reload,fset[0],250083)
    gen=[]
    for i,doc in enumerate(fset[0][:64]):
        ids=list(doc[:32]);base,be=generate(m,ids,0);adj,ae=generate(m,ids,bias);quant,qe=generate(reload,ids,bias)
        gen.append({'id':meta['selected_ids'][i],'base_text':tok.decode(base),'adjusted_text':tok.decode(adj),'native_text':tok.decode(quant),'base_eos':be,'adjusted_eos':ae,'native_eos':qe,'base_tokens':len(base),'adjusted_tokens':len(adj),'native_tokens':len(quant),'native_exact_sequence':adj==quant and ae==qe})
    timing={}
    for threads in (1,2,4):
        torch.set_num_threads(threads);row={}
        for label,model in (('fp32',m),('native_int8',reload)):
            v=[]
            for i in range(5):
                ids=list(fset[0][i][:96]);generate(model,ids,bias,8,False)
                t=time.perf_counter();generate(model,ids,bias,32,False);v.append((time.perf_counter()-t)*1000/32)
            row[label]={'median_ms_per_token':statistics.median(v),'samples':v}
        timing[str(threads)]=row
    report={'step':step,'scope':'EOS logit offset chosen only on selection256; matched held-out natural boundaries; autoregressive CPU timing with EOS disabled only for timing','bias':bias,'calibration_baseline':metrics(cal,0),'calibration_adjusted':metrics(cal,bias),'test_baseline':metrics(test,0),'test_adjusted':metrics(test,bias),'native_test_adjusted':metrics(qtest,bias),'native_reload_exact':True,'native_perplexity':tc.evaluate(reload,*fset),'fp32_perplexity':tc.evaluate(m,*fset),'native_bytes':file.stat().st_size,'generation_summary':{k:sum(v[k] for v in gen) for k in ('base_eos','adjusted_eos','native_eos','native_exact_sequence')},'generation_cases':gen,'latency':timing,'fresh_holdout':meta,'promotion':'blocked'}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F25_EOS_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('generation_cases','fresh_holdout')}),flush=True)
if __name__=='__main__':main()
