"""F58 quantization comparison. Fixed synthetic calibration, distinct probe seeds.
Report rejected modes rather than passing them based on timing alone.
"""
import json,pathlib,sys,time,statistics,resource
import torch
from batch55 import init
from quant58 import convert
from infer57 import forced,parity
from cache57 import decode
from model import BOS,USER,ASSISTANT,F
MODES=('fp32','fixed-all','fixed-ff','fixed-proj','fixed-qkv','dynamic-ff','dynamic-proj','dynamic-qkv')
def main(out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    # Test actual integer kernel support, do not claim native execution otherwise.
    supported=True
    try:
        z=torch._int_mm(torch.ones(8,128,dtype=torch.int8),torch.ones(128,128,dtype=torch.int8))
        assert z.dtype==torch.int32 and bool(z.eq(128).all())
    except (RuntimeError,NotImplementedError,AttributeError):supported=False
    arms=[];cpu0=time.process_time()
    for n in (256,512,1024):
        base=init(n).eval();g=torch.Generator().manual_seed(58011)
        calibration=[torch.randint(5,261,(1,t),generator=g) for t in (32,64,128,256)]
        prompt=[BOS,USER]+torch.randint(5,261,(n-19,),generator=torch.Generator().manual_seed(58012)).tolist()+[ASSISTANT]
        targets=torch.randint(5,261,(16,),generator=torch.Generator().manual_seed(58013)).tolist()
        result={}
        for mode in MODES:
            if mode.startswith('fixed') and not supported:continue
            if mode.startswith('dynamic') and 'x86' not in torch.backends.quantized.supported_engines:continue
            m,layers=(base,0) if mode=='fp32' else convert(base,mode,calibration)
            records={}
            for key,cached in [('full',False),('cache',True)]:
                forced(m,prompt,targets[:2],cached)
                runs=[forced(m,prompt,targets,cached) for _ in range(2)]
                logits=runs[0][0]
                assert torch.equal(logits,runs[1][0])
                free=decode(m,prompt,16,cached)
                records[key]=dict(logits=logits.tolist(),target_ids=targets,synthetic_target_nll=float(F.cross_entropy(logits,torch.tensor(targets))),free=free,
                    ttft_ms=statistics.median(r[1] for r in runs)*1000,incremental_decisions_per_second=15/statistics.median(r[2]-r[1] for r in runs))
            own=parity(records['full'],records['cache'])
            fp=parity(result['fp32']['raw']['full'] if mode!='fp32' else records['full'],records['full'])
            own_pass=own['max_logit_delta']<=1e-5 and own['argmax_matches']==16 and own['free_ids_equal'] and own['free_stop_equal']
            cross_pass=abs(fp['relative_nll_delta'])<=.01 and fp['argmax_matches']==16 and fp['free_ids_equal'] and fp['free_stop_equal']
            result[mode]=dict(layers=layers,cache_parity=own,fp32_parity=fp,cache_pass=own_pass,cross_precision_pass=cross_pass,
                raw=records,full={k:v for k,v in records['full'].items() if k not in ('logits','target_ids')},cache={k:v for k,v in records['cache'].items() if k not in ('logits','target_ids')})
            if mode=='fp32':assert own_pass
        for v in result.values():del v['raw']
        arms.append(dict(context=n,modes=result))
        print('FLASH58_QUANT',json.dumps({'context':n,'modes':{k:{a:b for a,b in v.items() if a not in ('full','cache')}|{'cached_rate':v['cache']['incremental_decisions_per_second']} for k,v in result.items()}}),flush=True)
    report=dict(scope='synthetic random initialized model; timings shared-process, not isolated RSS; no language qualification',integer_kernel_supported=supported,contexts=arms,
        cpu_seconds=time.process_time()-cpu0,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,optimizer_updates=0,training_admission=0)
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main(pathlib.Path(sys.argv[1]))
