"""Fixed trained-model inference evaluation. Calibration uses training fixtures only."""
import json,pathlib,sys,time,statistics
import torch
from learn59 import load,fixtures,STEPS,score
from model import Tokenizer,BOS,USER,ASSISTANT,canonical,require
from cache57 import decode
from infer57 import forced
from quant58 import convert
from learn58 import fixtures58,score as score58
from ledger54 import filehash
@torch.inference_mode()
def main(parent,root,out):
    root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);t=Tokenizer()
    reports={}
    for arm in ('continue','fresh'):
        p=root/arm/'checkpoint.pt';m,o,r=load(p,STEPS,arm,pathlib.Path(parent));m.eval()
        expected=json.loads((root/arm/'benchmark.json').read_text())
        panel=[x for x in fixtures() if x['split']=='new_combinations'][:32]
        calibration=[torch.tensor([[BOS,USER]+t.encode(x['prompt'])+[ASSISTANT]+t.encode(x['answer'])]) for x in fixtures() if x['split']=='train'][:32]
        reference=score(m,panel);base=score58(m,[x for x in fixtures58() if x['split']=='holdout'])
        require(base['cases']==expected['f58']['cases'],'archived control mismatch')
        modes={}
        for mode in ('fp32','fixed-ff','fixed-proj','fixed-qkv'):
            z,n=(m,0) if mode=='fp32' else convert(m,mode,calibration)
            s=score(z,panel);deltas=[];matches=decisions=0;rates={k:[] for k in ('full','cache')};greedy=0
            for x in panel:
                prompt=[BOS,USER]+t.encode(x['prompt'])+[ASSISTANT];targets=t.encode(x['answer'])+[4]
                a,_,at,_=forced(z,prompt,targets,False);b,_,bt,_=forced(z,prompt,targets,True)
                deltas.append(float((a-b).abs().max()));matches+=int((a.argmax(-1)==b.argmax(-1)).sum());decisions+=len(targets)
                rates['full'].append(len(targets)/at);rates['cache'].append(len(targets)/bt)
                u=decode(z,prompt,12,False);v=decode(z,prompt,12,True);greedy+=u['ids']==v['ids'] and u['stop_reason']==v['stop_reason']
            modes[mode]=dict(layers=n,cache_delta=max(deltas),argmax_matches=matches,decisions=decisions,greedy_agreement=greedy,
                median_decisions_per_second={k:statistics.median(v) for k,v in rates.items()},exact=s['exact'],eos=s['eos'],
                fp32_output_agreement=sum(a['actual']==b['actual'] and a['stop']==b['stop'] for a,b in zip(s['cases'],reference['cases'])),
                cache_pass=max(deltas)<=1e-5 and matches==decisions and greedy==len(panel))
            if mode=='fp32':require(modes[mode]['cache_pass'],'FP32 cache regression')
        reports[arm]=dict(checkpoint_sha256=filehash(p),modes=modes)
    (out/'inference.json').write_text(json.dumps(dict(scope='trained synthetic checkpoints; 32 fixed cases per arm; short-prompt timings, not production',arms=reports,optimizer_updates=0),indent=2)+'\n')
    print('FLASH59_INFERENCE',json.dumps(reports),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
