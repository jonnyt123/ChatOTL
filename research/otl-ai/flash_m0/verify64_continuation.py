"""F64 independent continuation audit; no learning or admission."""
import json,pathlib,sys,sqlite3,math,torch
from safetensors.torch import load_file
import continue64 as c
import verify63_continuation as v
from model import canonical,require,equal
import copy60 as copy
import primitive61 as prior
def main(parent,previous,audit,root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    initial=c.authenticate(audit,previous);root=pathlib.Path(root);previous=pathlib.Path(previous);hashes=v.verify_manifest(root)
    require((root/'fixtures.json').read_bytes()==canonical(c.fixtures()),'fixtures')
    slot,_=c.r.old.parents(parent);p=c.pools();reports={};total=0
    ledger=json.loads((root/'ledger.json').read_text())
    with sqlite3.connect(root/'ledger.sqlite') as db:
        db.row_factory=sqlite3.Row
        require(ledger==[dict(x) for x in db.execute('SELECT * FROM work ORDER BY id')],'ledger database')
    entries={x['id']:x for x in ledger}
    require(set(entries)=={'prior-frozen'}|{prefix+a for prefix in ('prior-','continuation-') for a in c.r.ARMS} and all(x['status']=='complete' for x in ledger),'reservation identities')
    for arm in c.r.ARMS:
        d=root/arm;b=json.loads((d/'benchmark.json').read_text());prev=json.loads((previous/arm/'benchmark.json').read_text())
        require(b['scope']==c.scope() and b['recovery_bit_exact'] and b['training_admission']==0 and b['cumulative_primary']==6000,'scope')
        require((b['primary_updates'],b['replay_updates'],b['positions'])==(c.MORE,c.REPLAY,(c.MORE+c.REPLAY)*c.r.BATCH*c.r.WIDTH),'accounting')
        for key,report in [('prior-',prev),('continuation-',b)]:
            z=entries[key+arm]
            require(z['arm']==arm and all(z[k]==report[k] for k in ('primary_updates','replay_updates','positions')) and math.isclose(z['cpu'],report['cpu_seconds'],rel_tol=0,abs_tol=1e-9),'ledger binding')
        m,o,rng=c.restore(d/'checkpoint.pt',arm,6000)
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in m.state_dict().values()),'finite FP32')
        require(len(o.state_dict()['state'])==len(list(m.parameters())),'optimizer coverage')
        require(all(int(s['step'])==6000 and all(torch.isfinite(t).all() for t in s.values() if torch.is_tensor(t)) for s in o.state_dict()['state'].values()),'optimizer')
        pm,po,pr=c.r.restore(previous/arm/'checkpoint.pt',arm,c.r.STEPS)
        for _ in range(c.MORE):c.sample(pr,p)
        require(pr.getstate()==rng.getstate(),'sampler')
        base,base_inf=c.evaluate(pm,slot);e,inf=c.evaluate(m,slot)
        require(e==b['evaluation'] and inf['pass_gate']==b['inference']['pass_gate'],'predictions/parity')
        count=0
        for panel in e['panels'].values():
            for j,z in enumerate(panel['cases']):
                symbols=''.join(chr(65+(j+i*3)%26) for i in range(2+j%7))
                text,tail=(z['text']+':'+','.join(symbols)).rsplit(':',1)
                require(all(len(x)==1 and 'A'<=x<='Z' for x in tail.split(',')),'operands')
                k=c.r.old.predict(c.r.old.probabilities(m,[dict(text=text)])[0],e['threshold'])
                actual,stop=('?','router_reject') if k==4 else copy.generate(slot,prior.PRIMS[k],''.join(tail.split(',')))[:2]
                require((k,actual,stop)==(z['route'],z['actual'],z['stop']),'raw pipeline')
                count+=1
        total+=count
        reports[arm]=dict(tensors=len(m.state_dict()),optimizer_states=len(o.state_dict()['state']),reproduced_cases=count,evaluation=v.compact(e),prior_same_panel=v.compact(base),prior_inference=base_inf,inference=inf,qualification=v.qualification(e,inf,base),promotion=False)
    frozen=json.loads((previous/'frozen.json').read_text());z=entries['prior-frozen']
    require(z['arm']=='frozen' and z['primary_updates']==z['replay_updates']==z['positions']==0 and math.isclose(z['cpu'],frozen['cpu_seconds'],abs_tol=1e-9),'frozen accounting')
    require(math.isclose(sum(x['cpu'] for x in ledger if x['id'].startswith('prior-')),initial['recorded_cpu_seconds'],rel_tol=0,abs_tol=1e-9),'initial CPU')
    primary=sum(x['primary_updates'] for x in ledger);replay=sum(x['replay_updates'] for x in ledger);positions=sum(x['positions'] for x in ledger);cpu=sum(x['cpu'] for x in ledger)
    require(primary==18000 and replay==120 and positions==18554880 and 0<=cpu<=43200,'budget')
    require(all(sum(x['primary_updates'] for x in ledger if x['arm']==a)==6000 for a in c.r.ARMS),'per-arm cap')
    pathlib.Path(out).write_text(json.dumps(dict(verified_hashes=len(hashes),reports=reports,primary_updates=primary,replay_updates=replay,positions=positions,recorded_cpu_seconds=cpu,reproduced_cases=total,optimizer_updates=0,training_admission=0,promotion='blocked'),indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
