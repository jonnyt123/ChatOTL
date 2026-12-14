"""Independent retained F63 audit, no optimizer updates or admissions."""
import json,pathlib,sys,random,torch
import router63 as r
import router62 as old
import primitive61 as prior
import copy60 as copy
from model import require,canonical
from ledger54 import filehash
from run61 import split_request
def main(parent,root,out):
    root=pathlib.Path(root);hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);n=n.removeprefix('./');p=pathlib.Path(n)
        require(not p.is_absolute() and '..' not in p.parts and n not in hashes,'manifest path')
        require(filehash(root/p)==h,'hash');hashes[n]=h
    require(set(hashes)=={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}-{'SHA256SUMS'},'manifest coverage')
    # Existing audit mode reloads tensors, verifies optimizer steps and sampler RNG,
    # reproduces every evaluation and checks cross-runner inference qualification.
    r.main(parent,str(root),'audit')
    slot,frozen=old.parents(parent);reports={};cpu=0;updates=0;positions=0
    for arm in ('frozen',*r.ARMS):
        d=root/arm;b=json.loads((d/'benchmark.json').read_text());m=frozen
        if arm!='frozen':
            m,o,rng=r.restore(d/'checkpoint.pt',arm,frozen,r.STEPS)
            require(b['recovery_bit_exact'] and b['primary_updates']==r.STEPS and b['replay_updates']==r.REPLAY,'recovery/accounting')
            require(b['positions']==(r.STEPS+r.REPLAY)*8*r.WIDTH,'positions')
        else:require(b['primary_updates']==b['replay_updates']==b['positions']==0,'frozen')
        require(all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in m.state_dict().values()),'FP32 finite')
        e=b['evaluation'];count=0
        for s,panel in e['panels'].items():
            for j,c in enumerate(panel['cases']):
                symbols=''.join(chr(65+(j+i*3)%26) for i in range(2+j%7))
                # F63 fixture templates can themselves contain a colon. The
                # explicit operand delimiter is the last colon, not the first.
                raw=c['text']+':'+','.join(symbols)
                ins,tail=raw.rsplit(':',1)
                require(ins==c['text'] and all(len(x)==1 and 'A'<=x<='Z' for x in tail.split(',')),'operand syntax')
                operands=''.join(tail.split(','))
                k=old.predict(old.probabilities(m,[dict(text=ins)])[0],e['threshold'])
                actual,stop=('?','router_reject') if k==4 else copy.generate(slot,prior.PRIMS[k],operands)[:2]
                require((k,actual,stop)==(c['route'],c['actual'],c['stop']),'pipeline')
                count+=1
        inf=r.parity(m,e)
        require(inf['pass_gate']==b['inference']['pass_gate'],'parity')
        cpu+=b['cpu_seconds'];updates+=b['primary_updates']+b['replay_updates'];positions+=b['positions']
        reports[arm]=dict(parameters=b['parameters'],tensors=len(m.state_dict()),optimizer_states=0 if arm=='frozen' else len(o.state_dict()['state']),cases=count,semantic_gate=e['semantic_gate'],inference=inf,archived_raw=e['panels']['archive61']['raw']['exact'],validation_feasible=e['validation_feasible'])
    require(updates==len(r.ARMS)*(r.STEPS+r.REPLAY) and positions<=49152000 and 0<=cpu<=3600,'resource record')
    result=dict(verified_hashes=len(hashes),reports=reports,all_predictions_reproduced=True,raw_last_delimiter_pipeline_reexecuted=True,recorded_learning_cpu_seconds=cpu,actual_updates=updates,actual_positions=positions,training_admission=0,optimizer_updates=0)
    pathlib.Path(out).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
