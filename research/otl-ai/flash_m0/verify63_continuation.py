"""Independent continuation snapshot audit. Never trains or grants admission."""
import json,pathlib,sys,torch,random,sqlite3,math
from safetensors.torch import load_file
import continue63 as c
from model import require,equal,canonical
from ledger54 import filehash
import copy60 as copy
import primitive61 as prior
def verify_manifest(root):
    root=pathlib.Path(root);hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);n=n.removeprefix('./');q=pathlib.Path(n)
        require(not q.is_absolute() and '..' not in q.parts and n not in hashes,'manifest path')
        require(filehash(root/q)==h,'hash');hashes[n]=h
    require(set(hashes)=={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}-{'SHA256SUMS'},'manifest coverage')
    return hashes
def compact(e):
    return dict(threshold=e['threshold'],validation_feasible=e['validation_feasible'],semantic_gate=e['semantic_gate'],panels={s:{k:v for k,v in z.items() if k!='cases'} for s,z in e['panels'].items()})
def qualification(e,inf,prior_e):
    """Report each predeclared gate separately; never grant deployment admission."""
    gates={}
    for name in ('lexical','template','combined'):
        z=e['panels'][name]['calibrated']
        valid=z['valid'];accepted=valid-z['false_reject'];correct=accepted-z['wrong_accepted']
        gates[name]=dict(valid_acceptance=accepted/valid if valid else 0,invalid_false_acceptance=z['false_accept']/z['invalid'] if z['invalid'] else 1,accepted_valid_accuracy=correct/accepted if accepted else 0,passed=c.r.gate(z))
    archive={name:dict(before=panel['raw']['exact'],after=e['panels'][name]['raw']['exact']) for name,panel in prior_e['panels'].items() if name.startswith('archive')}
    archive61=e['panels']['archive61']['raw']['exact']
    archive_nonregression=all(x['after']>=x['before'] for x in archive.values())
    return dict(fresh=gates,validation_feasible=e['validation_feasible'],archive61_raw=archive61,archive61_pass=archive61>=41,archive_nonregression=archive_nonregression,fp32_pass=inf['pass_gate'],qualified=bool(e['validation_feasible'] and all(x['passed'] for x in gates.values()) and archive61>=41 and archive_nonregression and inf['pass_gate']),deployment_admission=0)

def main(parent,previous,audit,root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    verified=c.authenticate(audit,previous);root=pathlib.Path(root);hashes=verify_manifest(root)
    require((root/'fixtures.json').read_bytes()==canonical(c.fixtures()),'fixture bytes')
    slot,frozen=c.old.parents(parent);p=c.pools();reports={}
    base,parity=c.evaluate(frozen,slot);reports['frozen']=dict(evaluation=compact(base),inference=parity)
    total=0;measurements={}
    for arm in c.r.ARMS:
        d=root/arm;b=json.loads((d/'benchmark.json').read_text())
        require(b['scope']==c.scope() and b['primary_updates']==c.MORE and b['replay_updates']==c.REPLAY and b['recovery_bit_exact'],'scope/recovery')
        require(b['positions']==(c.MORE+c.REPLAY)*8*c.r.WIDTH and b['cumulative_primary']==c.r.STEPS+c.MORE and b['training_admission']==0,'benchmark accounting')
        require(math.isfinite(b['cpu_seconds']) and 0<=b['cpu_seconds']<=1200,'benchmark CPU')
        measurements[arm]=b
        m,o,rng=c.restore(d/'checkpoint.pt',arm,frozen,c.r.STEPS+c.MORE)
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        require(all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in m.state_dict().values()),'FP32 finite')
        require(len(o.state_dict()['state'])==len(list(m.parameters())),'optimizer coverage')
        require(all(int(st['step'])==c.r.STEPS+c.MORE and all(torch.isfinite(v).all() for v in st.values() if torch.is_tensor(v)) for st in o.state_dict()['state'].values()),'optimizer')
        pm,po,pr=c.r.restore(pathlib.Path(previous)/arm/'checkpoint.pt',arm,frozen,c.r.STEPS)
        for _ in range(c.MORE):c.sampler(pr,arm,p)
        require(pr.getstate()==rng.getstate(),'sampler continuation')
        base,base_inf=c.evaluate(pm,slot)
        e,inf=c.evaluate(m,slot);require(e==b['evaluation'],'predictions')
        require(inf['pass_gate']==b['inference']['pass_gate'],'inference gate')
        count=0
        for panel in e['panels'].values():
            for j,z in enumerate(panel['cases']):
                symbols=''.join(chr(65+(j+i*3)%26) for i in range(2+j%7))
                text,tail=(z['text']+':'+','.join(symbols)).rsplit(':',1)
                require(all(len(x)==1 and 'A'<=x<='Z' for x in tail.split(',')),'operands')
                k=c.old.predict(c.old.probabilities(m,[dict(text=text)])[0],e['threshold'])
                actual,stop=('?','router_reject') if k==4 else copy.generate(slot,prior.PRIMS[k],''.join(tail.split(',')))[:2]
                require((k,actual,stop)==(z['route'],z['actual'],z['stop']),'raw pipeline')
                count+=1
        total+=count
        archives={s:dict(before=z['raw']['exact'],after=e['panels'][s]['raw']['exact']) for s,z in base['panels'].items() if s.startswith('archive')}
        reports[arm]=dict(evaluation=compact(e),inference=inf,prior_same_panel=compact(base),prior_inference=base_inf,archive_comparison=archives,optimizer_states=len(o.state_dict()['state']),tensors=len(m.state_dict()),reproduced_cases=count,qualification=qualification(e,inf,base),promotion=False)
    ledger=json.loads((root/'ledger.json').read_text())
    with sqlite3.connect(root/'ledger.sqlite') as db:
        db.row_factory=sqlite3.Row
        require(ledger==[dict(x) for x in db.execute('SELECT * FROM work ORDER BY id')],'ledger database')
    require(len(ledger)==6 and all(z['status']=='complete' for z in ledger),'reservations')
    by_id={z['id']:z for z in ledger}
    require(set(by_id)=={prefix+a for prefix in ('prior-','continuation-') for a in c.r.ARMS},'ledger identities')
    require(math.isclose(sum(by_id['prior-'+a]['cpu'] for a in c.r.ARMS),verified['cpu_seconds'],rel_tol=0,abs_tol=1e-9),'prior CPU')
    for a in c.r.ARMS:
        z=by_id['continuation-'+a];b=measurements[a]
        require(z['arm']==a and (z['primary_updates'],z['replay_updates'],z['positions'])==(b['primary_updates'],b['replay_updates'],b['positions']) and math.isclose(z['cpu'],b['cpu_seconds'],rel_tol=0,abs_tol=1e-9),'ledger arm reconciliation')
        z=by_id['prior-'+a];require(z['arm']==a and (z['primary_updates'],z['replay_updates'],z['positions'])==(2000,20,1034240),'prior arm accounting')
    primary=sum(z['primary_updates'] for z in ledger);replay=sum(z['replay_updates'] for z in ledger);positions=sum(z['positions'] for z in ledger);cpu=sum(z['cpu'] for z in ledger)
    require(primary==18000 and replay==120 and positions==9277440 and 0<=cpu<=43200,'cumulative bounds')
    require(all(sum(z['primary_updates'] for z in ledger if z['arm']==a)==6000 for a in c.r.ARMS),'per-arm cap')
    pathlib.Path(out).write_text(json.dumps(dict(verified_hashes=len(hashes),reports=reports,reproduced_cases=total,primary_updates=primary,replay_updates=replay,positions=positions,recorded_cpu_seconds=cpu,training_admission=0,optimizer_updates=0,promotion='blocked'),indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
