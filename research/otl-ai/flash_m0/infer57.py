"""Matched isolated batch-one inference probes. Random initialized synthetic models.
No language quality claims, no fitting, no optimizer updates.
"""
import json,math,pathlib,resource,statistics,sys,tempfile,time
import torch
from torch import nn
from model import F,EOS,BOS,USER,ASSISTANT,require,equal
from batch55 import init
from cache57 import Cache,decode
from smoke import quant_roundtrip,sha
from ledger54 import Ledger54
from ledger57 import run_probe
@torch.inference_mode()
def forced(m,prompt,targets,cached):
    c=Cache(m) if cached else None;seq=list(prompt);logits=[];first=None;start=time.perf_counter()
    for i,target in enumerate(targets):
        x=torch.tensor([seq if not cached or i==0 else seq[-1:]])
        z=(c.append(x) if cached else m(x))[0,-1]
        if i==0:first=time.perf_counter()-start
        logits.append(z.clone());seq.append(target)
    end=time.perf_counter()-start
    return torch.stack(logits),first,end,c.bytes if c else 0
def prepared(n,precision,root):
    m=init(n).eval();native_layers=0
    if precision=='stored':
        p=root/'stored.safetensors';m=quant_roundtrip(m,p);size=p.stat().st_size
    elif precision=='native':
        require('x86' in torch.backends.quantized.supported_engines,'native x86 unavailable')
        torch.backends.quantized.engine='x86'
        m=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8)
        native_layers=sum(isinstance(k,torch.ao.nn.quantized.dynamic.Linear) for k in m.modules());require(native_layers==16,'native layer count')
        p=root/'native.pt';torch.save(m.state_dict(),p);size=p.stat().st_size
        original=m(torch.tensor([[BOS,USER,ASSISTANT]])).detach()
        other=torch.ao.quantization.quantize_dynamic(init(n).eval(),{nn.Linear},dtype=torch.qint8)
        other.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));m=other
        require(torch.equal(original,m(torch.tensor([[BOS,USER,ASSISTANT]]))),'native reload parity')
    else:
        p=root/'fp32.pt';torch.save(m.state_dict(),p);size=p.stat().st_size
    return m,size,native_layers
def probe(n,precision,mode,output):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as d:
        m,size,layers=prepared(n,precision,pathlib.Path(d));cached=mode=='cache'
        g=torch.Generator().manual_seed(57001)
        prompt=[BOS,USER]+torch.randint(5,261,(n-35,),generator=g).tolist()+[ASSISTANT]
        targets=torch.randint(5,261,(32,),generator=g).tolist()
        require(len(prompt)==n-32,'matched prompt')
        # Warm-up on same precision/runner; no other inference mode in this process.
        forced(m,prompt,targets[:2],cached)
        runs=[forced(m,prompt,targets,cached) for _ in range(3)]
        z=runs[0][0];require(all(torch.equal(z,r[0]) for r in runs),'nondeterministic logits')
        ttft=statistics.median(r[1] for r in runs);total=statistics.median(r[2] for r in runs)
        free=decode(m,prompt,32,cached)
        edge=decode(m,prompt+targets,2,cached);require(edge['stop_reason'] in ('context','eos'),'overflow stop')
        nll=float(F.cross_entropy(z,torch.tensor(targets)))
        result=dict(context=n,precision=precision,mode=mode,threads=4,prompt_tokens=len(prompt),forced_decisions=32,
            forced_ttft_ms=1000*ttft,forced_total_seconds=total,forced_incremental_decisions_per_second=31/statistics.median(r[2]-r[1] for r in runs),
            free=free,edge_stop=edge['stop_reason'],peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cache_bytes=runs[0][3],
            serialized_bytes=size,native_linear_layers=layers,synthetic_target_nll=nll,logits=z.tolist(),target_ids=targets,
            scope='random initialized synthetic tokens, not trained response quality')
        output.write_text(json.dumps(result))
def parity(a,b):
    x=torch.tensor(a['logits']);y=torch.tensor(b['logits'])
    require(a['target_ids']==b['target_ids'],'target mismatch')
    return dict(max_logit_delta=float((x-y).abs().max()),argmax_matches=int((x.argmax(-1)==y.argmax(-1)).sum()),
        forced_decisions=len(x),relative_nll_delta=(b['synthetic_target_nll']/a['synthetic_target_nll']-1),
        free_ids_equal=a['free']['ids']==b['free']['ids'],free_stop_equal=a['free']['stop_reason']==b['free']['stop_reason'])
def main(out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    cpu0=time.process_time();reports=[]
    with tempfile.TemporaryDirectory() as d:
        p=pathlib.Path(d);ledger=Ledger54(p/'ledger.db','a'*64,'b'*64)
        precisions=['fp32','stored']+(['native'] if 'x86' in torch.backends.quantized.supported_engines else [])
        for n in (256,512,1024):
            results={}
            for precision in precisions:
                for mode in ('full','cache'):
                    key=precision+'-'+mode;path=p/f'{n}-{key}.json'
                    # Reopen same persistent ledger for each child, never reset reservations.
                    cpu=run_probe(Ledger54(p/'ledger.db','a'*64,'b'*64),n,precision,mode,path)
                    r=json.loads(path.read_text());r['child_cpu_seconds']=cpu;results[key]=r
            comparisons={k:parity(results[k+'-full'],results[k+'-cache']) for k in precisions}
            quant={k:parity(results['fp32-full'],results[k+'-full']) for k in precisions if k!='fp32'}
            for k,v in comparisons.items():
                v['cache_parity_pass']=v['max_logit_delta']<=1e-5 and v['argmax_matches']==32 and v['free_ids_equal'] and v['free_stop_equal']
            for k,v in quant.items():
                v['synthetic_quant_control_pass']=abs(v['relative_nll_delta'])<=.01 and v['argmax_matches']==32 and v['free_ids_equal'] and v['free_stop_equal']
            r=dict(context=n,cache_comparisons=comparisons,quantization_comparisons=quant,
                arms={k:{a:b for a,b in v.items() if a not in ('logits','target_ids')} for k,v in results.items()})
            require(comparisons['fp32']['cache_parity_pass'],'FP32 cache regression')
            require(comparisons['stored']['cache_parity_pass'],'stored cache regression')
            reports.append(r);print('FLASH57_INFERENCE',json.dumps(r),flush=True)
        snap=Ledger54(p/'ledger.db','a'*64,'b'*64).snapshot()
        require(snap['pending']==0 and snap['halted'] is None,'ledger failure')
        require(snap['primary_updates']==snap['reserved_positions']==0,'inference changed training counts')
    report=dict(scope='synthetic initialized models; no updates or real quality qualification',contexts=reports,ledger=snap,
        parent_cpu_seconds=time.process_time()-cpu0,torch=torch.__version__,cpu=next((l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),
        native_supported='native' in precisions,optimizer_updates=0,training_admission=0,final_evaluation_admission=0)
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='--probe':probe(int(sys.argv[2]),sys.argv[3],sys.argv[4],pathlib.Path(sys.argv[5]))
    else:main(pathlib.Path(sys.argv[1]))
