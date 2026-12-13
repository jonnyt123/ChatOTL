"""Independent comparison of latest causal and grounded controls on new evaluation groups."""
import json,pathlib,sys
import torch
from quality30 import load,narrative,confidence,Wide,Deep12,Expanded,rc,tc,ROOT
from facts_grounded30 import Grounded,fixtures,composed,p,t
from calibrate32 import response_fit
from fresh33 import fresh
def blocked(root):
    keys=set()
    paths=('foundation22/response-output','foundation29/paired-output','foundation30/grounded-output','foundation32/grounded-output','foundation30/quality-output','foundation29/human-output','foundation30/human-output')
    def recurse(v):
        if isinstance(v,list):
            for item in v:recurse(item)
        elif isinstance(v,dict):
            if isinstance(v.get('prompt'),str):keys.add(t.norm(v['prompt']))
            else:
                for item in v.values():recurse(item)
    for path in paths:
        d=root/path
        for line in (d/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(d/n)==h
        recurse(json.loads((d/'benchmark.json').read_text()))
        for name in ('training.jsonl','new-training.jsonl','human-train.jsonl','human-test.jsonl'):
            f=d/name
            if f.exists():
                for line in f.open(encoding='utf-8'):recurse(json.loads(line))
    return keys
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(330091)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    fset,meta=fresh(out.parent/'fresh',tok)
    specs=[('wide-parent','foundation30/wide-output','model',324640,Wide),('wide','foundation31/wide-output','model',348640,Wide),('deep','foundation32/deep-output','model',300640,Deep12),('scale','foundation32/scale-output','wideff',234640,Expanded)]
    narr={name:narrative(load(root,path,stem,step,cls),fset[0]) for name,path,stem,step,cls in specs}
    used=blocked(root);rows=[]
    for generator,seed in ((fixtures,330098),(composed,330099)):
        selected=[]
        data=generator(1536,seed,True)
        for i in range(0,len(data),2):
            pair=data[i:i+2];keys={t.norm(v['prompt']) for v in pair}
            if len(keys)!=2 or keys&used or any(p.encode(tok,v) is None for v in pair):continue
            used.update(keys);selected.extend(pair)
            if len(selected)==512:break
        assert len(selected)==512
        rows.extend(selected)
    response={}
    for name,path,step in (('grounded-parent','foundation30/grounded-output',162640),('grounded','foundation32/grounded-output',174640)):
        m=load(root,path,'response',step,Grounded)
        q=confidence(m,tok,rows)
        q['calibration']=response_fit(q['cases'])
        response[name]=q
    report={'narrative':narr,'response_confidence':response,'fresh_holdout':meta,'scope':'new prompt-disjoint synthetic complete pairs; calibration fit and test split by complete pairs; new official story subset; not human-rated general competence','promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F33_QUALITY_RESULT',json.dumps({'narrative':narr,'response':{k:{a:b for a,b in v.items() if a!='cases'} for k,v in response.items()}}),flush=True)
if __name__=='__main__':main()
