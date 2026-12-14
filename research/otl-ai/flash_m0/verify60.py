"""Independent F60 frozen artifact and accounting audit, no updates."""
import collections,json,pathlib,random,sys
import torch
from safetensors.torch import load_file
from copy60 import fixtures,training,choose,batch,restore,evaluate,scope,STEPS,REPLAY,N,END
from run60 import ARMS
from model import canonical,equal,require
from ledger54 import filehash
def main(root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);root=pathlib.Path(root);hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);n=n.removeprefix('./');require(not pathlib.Path(n).is_absolute() and '..' not in pathlib.Path(n).parts and n not in hashes,'manifest path');require(filehash(root/n)==h,'hash mismatch');hashes[n]=h
    require(set(hashes)=={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}-{'SHA256SUMS'},'coverage')
    reports={}
    for arm in ARMS:
        p=root/arm;d=json.loads((p/'benchmark.json').read_text());require(d['scope']==scope(arm) and (p/'fixtures.json').read_bytes()==canonical(fixtures()),'fixture mismatch')
        r=random.Random(60003);counts=collections.Counter();tail=collections.Counter();rows=training(arm)
        for i in range(STEPS):
            ins,lens,prev,y=batch(choose(r,arm,rows));c=dict(positions=ins.numel()+len(lens)*N+prev.numel(),targets=int(y.ne(-100).sum()),eos=int(y.eq(END).sum()));counts.update(c)
            if i>=STEPS-REPLAY:tail.update(c)
        require(d['primary']==dict(counts) and d['replay']==dict(tail) and d['recovery_bit_exact'],'exposures/recovery')
        m,o,s=restore(p/'checkpoint.pt',arm,STEPS);require(s.getstate()==r.getstate(),'sampler')
        require(equal(load_file(str(p/'weights.safetensors')),m.state_dict()),'binary mismatch')
        require(all(torch.isfinite(v).all() for v in m.state_dict().values()),'finite weights')
        states=o.state_dict()['state'];require(len(states)==len(list(m.parameters())),'optimizer count')
        for st in states.values():
            require(int(st['step'])==STEPS,'optimizer steps')
            require(all(torch.isfinite(v).all() for v in st.values() if torch.is_tensor(v)),'finite optimizer')
        scores=evaluate(m);require(scores==d['scores'],'prediction mismatch')
        reports[arm]=dict(parameters=d['parameters'],weight_tensors=len(m.state_dict()),optimizer_states=len(states),primary=dict(counts),replay=dict(tail),scores={mode:{p:{k:v for k,v in s.items() if k!='cases'} for p,s in ps.items()} for mode,ps in scores.items()},reproduced_cases=sum(s['count'] for ps in scores.values() for s in ps.values()))
    ledger=json.loads((root/'ledger.json').read_text());require(ledger['actual_updates']==len(ARMS)*(STEPS+REPLAY) and ledger['actual_positions']==sum(x['primary']['positions']+x['replay']['positions'] for x in reports.values()),'ledger totals')
    result=dict(scope='independent retained structured specialist audit; zero training',verified_hashes=len(hashes),reports=reports,all_specialist_cases_reproduced=True,training_admission=0)
    pathlib.Path(out).write_text(json.dumps(result,indent=2)+'\n');print('FLASH60_AUDIT',json.dumps(result),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
