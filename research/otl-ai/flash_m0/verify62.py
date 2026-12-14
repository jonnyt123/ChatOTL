"""Independent F62 retained checkpoint, exposure, calibration and inference audit.
No training. Timing is CPU classifier inference, not language-model throughput."""
import json,pathlib,random,sys,time,statistics
import torch
from safetensors.torch import load_file
import router62 as r
from model import canonical,equal,require
from ledger54 import filehash
from run61 import split_request
import copy60 as copy
import primitive61 as prior
def main(parent,root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);root=pathlib.Path(root);hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);n=n.removeprefix('./')
        require(not pathlib.Path(n).is_absolute() and '..' not in pathlib.Path(n).parts and n not in hashes,'manifest path')
        require(filehash(root/n)==h,'hash');hashes[n]=h
    require(set(hashes)=={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}-{'SHA256SUMS'},'coverage')
    slot,frozen=r.parents(parent);reports={}
    for arm in ('frozen',*r.ARMS):
        p=root/arm;d=json.loads((p/'benchmark.json').read_text())
        require((p/'fixtures.json').read_bytes()==canonical(r.fixtures()),'fixtures')
        if arm=='frozen':m=frozen;require(d['primary_updates']==d['replay_updates']==0,'frozen')
        else:
            require(d['scope']==r.scope(arm) and d['primary_updates']==r.STEPS and d['replay_updates']==r.REPLAY and d['recovery_bit_exact'],'scope/recovery')
            require(d['primary']==dict(positions=r.STEPS*8*r.WIDTH,targets=r.STEPS*8) and d['replay']==dict(positions=r.REPLAY*8*r.WIDTH,targets=r.REPLAY*8),'accounting')
            m,o,s=r.restore(p/'checkpoint.pt',arm)
            rng=random.Random(62003);data=r.training(arm)
            for i in range(r.STEPS):r.choose(rng,arm,data)
            require(s.getstate()==rng.getstate(),'sampler')
            require(equal(load_file(str(p/'weights.safetensors')),m.state_dict()),'weights')
            require(len(o.state_dict()['state'])==len(list(m.parameters())),'optimizer count')
            for st in o.state_dict()['state'].values():
                require(int(st['step'])==r.STEPS and all(torch.isfinite(v).all() for v in st.values() if torch.is_tensor(v)),'optimizer state')
        require(all(torch.isfinite(v).all() for v in m.state_dict().values()),'finite')
        e=r.evaluate(m,slot);old=d['evaluation']
        require(e==old,'evaluation including validation threshold and all outcomes')
        panel=[x for x in r.fixtures() if x['split']=='test'];x,y=r.batch(panel)
        with torch.inference_mode():
            m.eval();m(x[:8]);single=torch.cat([m(t[None,:]) for t in x])
            batched=torch.cat([m(t) for t in x.split(8)])
            delta=float((single-batched).abs().max());a=single.softmax(1).tolist();b=batched.softmax(1).tolist();threshold=e['threshold']
            agrees=sum(r.predict(u,threshold)==r.predict(v,threshold) for u,v in zip(a,b))
            rates=[]
            for _ in range(3):
                t=time.perf_counter()
                for v in x:m(v[None,:])
                rates.append(len(x)/(time.perf_counter()-t))
        # Independently run raw delimiter extraction, routing and the frozen executor.
        for split,z in e['panels'].items():
            rows=[x for x in r.fixtures() if x['split']==split]
            for j,(row,case) in enumerate(zip(rows,z['cases'])):
                symbols=''.join(chr(65+(j+i*3)%26) for i in range(2+j%7))
                ins,operands=split_request(row['text']+':'+','.join(symbols))
                k=r.predict(r.probabilities(m,[dict(text=ins)])[0],e['threshold'])
                actual,stop=('?','router_reject') if k==4 else copy.generate(slot,prior.PRIMS[k],operands)[:2]
                require((k,actual,stop)==(case['route'],case['actual'],case['stop']),'raw request reproduction')
        by={}
        for split,z in e['panels'].items():
            by[split]={}
            for kind in sorted({c['kind'] for c in z['cases']}):
                cs=[c for c in z['cases'] if c['kind']==kind]
                by[split][kind]=dict(count=len(cs),raw_exact=sum(c['label']==c['raw'] for c in cs),exact=sum(c['label']==c['route'] for c in cs),accepted=sum(c['route']<4 for c in cs),end_to_end=sum(c['exact'] for c in cs))
        reports[arm]=dict(parameters=sum(v.numel() for v in m.parameters()),tensors=len(m.state_dict()),threshold=e['threshold'],panels={k:{a:b for a,b in v.items() if a!='cases'} for k,v in e['panels'].items()},by_kind=by,
            inference=dict(count=len(panel),max_logit_delta=delta,calibrated_agreement=agrees,pass_gate=delta<=2e-5 and agrees==len(panel),median_single_requests_per_second=statistics.median(rates)))
    ledger=json.loads((root/'ledger.json').read_text())
    require(ledger['actual_updates']==len(r.ARMS)*(r.STEPS+r.REPLAY) and ledger['actual_positions']==len(r.ARMS)*(r.STEPS+r.REPLAY)*8*r.WIDTH,'ledger')
    result=dict(scope='independent synthetic audit, no training',verified_hashes=len(hashes),reports=reports,all_predictions_reproduced=True,raw_delimiter_pipeline_reexecuted=True,training_admission=0,optimizer_updates=0)
    pathlib.Path(out).write_text(json.dumps(result,indent=2)+'\n');print('FLASH62_AUDIT',json.dumps({k:v for k,v in result.items() if k!='reports'}),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
