"""Independent F64 audit: no training, no deployment admission."""
import json,pathlib,sys,random,math,torch
from safetensors.torch import load_file
import router64 as r
import verify63_continuation as v
from model import canonical,require,equal
import copy60 as copy
import primitive61 as prior
def main(parent,previous,audit,root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    r.authenticate(audit,previous);root=pathlib.Path(root);hashes=v.verify_manifest(root)
    require((root/'fixtures.json').read_bytes()==canonical(r.fixtures()),'fixtures')
    slot,frozen=r.old.parents(parent);p=r.pools()
    control,_,_=r.c.restore(pathlib.Path(previous)/'factor/checkpoint.pt','factor',frozen,6000)
    base,base_inf=r.evaluate(control,slot);old=json.loads((root/'frozen.json').read_text())
    require(base==old['evaluation'] and base_inf['pass_gate']==old['inference']['pass_gate'],'frozen predictions')
    ledger=json.loads((root/'ledger.json').read_text());require([x['arm'] for x in ledger]==list(r.ARMS),'ledger identities')
    reports={};total=0
    for arm,entry in zip(r.ARMS,ledger):
        d=root/arm;b=json.loads((d/'benchmark.json').read_text())
        require(b['scope']==r.scope() and b['recovery_bit_exact'] and b['primary_updates']==r.STEPS and b['replay_updates']==r.REPLAY and b['training_admission']==0,'scope')
        require(entry=={k:b[k] for k in ('arm','primary_updates','replay_updates','positions','cpu_seconds')},'ledger binding')
        require(b['positions']==(r.STEPS+r.REPLAY)*r.BATCH*r.WIDTH and math.isfinite(b['cpu_seconds']) and 0<=b['cpu_seconds']<=3600,'accounting')
        m,o,rng=r.restore(d/'checkpoint.pt',arm,r.STEPS)
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in m.state_dict().values()),'finite FP32')
        require(len(o.state_dict()['state'])==len(list(m.parameters())),'optimizer coverage')
        require(all(int(s['step'])==r.STEPS and all(torch.isfinite(t).all() for t in s.values() if torch.is_tensor(t)) for s in o.state_dict()['state'].values()),'optimizer')
        q=random.Random(64002)
        for _ in range(r.STEPS):r.sample(q,p)
        require(q.getstate()==rng.getstate(),'sampler')
        e,inf=r.evaluate(m,slot);require(e==b['evaluation'] and inf['pass_gate']==b['inference']['pass_gate'],'predictions/parity')
        count=0
        for panel in e['panels'].values():
            for j,z in enumerate(panel['cases']):
                symbols=''.join(chr(65+(j+i*3)%26) for i in range(2+j%7))
                text,tail=(z['text']+':'+','.join(symbols)).rsplit(':',1)
                require(all(len(x)==1 and 'A'<=x<='Z' for x in tail.split(',')),'operands')
                k=r.old.predict(r.old.probabilities(m,[dict(text=text)])[0],e['threshold'])
                actual,stop=('?','router_reject') if k==4 else copy.generate(slot,prior.PRIMS[k],''.join(tail.split(',')))[:2]
                require((k,actual,stop)==(z['route'],z['actual'],z['stop']),'raw pipeline')
                count+=1
        total+=count
        reports[arm]=dict(parameters=b['parameters'],tensors=len(m.state_dict()),optimizer_states=len(o.state_dict()['state']),reproduced_cases=count,evaluation=v.compact(e),inference=inf,qualification=v.qualification(e,inf,base),promotion=False)
    primary=sum(x['primary_updates'] for x in ledger);replay=sum(x['replay_updates'] for x in ledger);positions=sum(x['positions'] for x in ledger);cpu=sum(x['cpu_seconds'] for x in ledger)+old['cpu_seconds']
    require(primary==12000 and replay==60 and positions==12349440 and cpu<=43200,'budget')
    pathlib.Path(out).write_text(json.dumps(dict(verified_hashes=len(hashes),reports=reports,frozen=dict(evaluation=v.compact(base),inference=base_inf),primary_updates=primary,replay_updates=replay,positions=positions,recorded_cpu_seconds=cpu,reproduced_cases=total,optimizer_updates=0,training_admission=0,promotion='blocked'),indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
