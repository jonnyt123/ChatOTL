"""Independent F67 audit. Reacquire pinned corpora, reproduce outcomes and
reconstruct exposures; no optimizer updates and no deployment admission."""
import hashlib,json,math,pathlib,random,sqlite3,sys,torch
from safetensors.torch import load_file
import language67 as l
import challenge66 as challenge
import verify63_continuation as v
import verify66 as v66
from model import canonical,require,equal
from ledger54 import filehash
def compare_language(actual,retained):
    require(set(actual)==set(retained),'natural panels')
    for k,a in actual.items():
        b=retained[k]
        require(set(a)==set(b),'natural fields')
        for key in a:
            if key=='cosine_by_label':
                require(len(a[key])==len(b[key]) and all(math.isclose(x,y,rel_tol=0,abs_tol=2e-5) for x,y in zip(a[key],b[key])),'cosine reproduction')
            elif key=='masked_nll':
                require(math.isclose(a[key],b[key],rel_tol=0,abs_tol=2e-5),'masked NLL reproduction')
            else:require(a[key]==b[key],'natural exact reproduction '+key)
def parity(a,b):
    for z in (a,b):
        require(math.isfinite(z['max_delta']) and z['count']>0 and z['max_delta']>=0,'parity bounds')
        require(z['pass_gate']==(z['max_delta']<=2e-5 and z['agreement']==z['count']),'parity gate')
    require(a['pass_gate']==b['pass_gate'],'cross-runner parity gate')
def exposures(rng,p):
    all_ids={k:set() for k in ('snli','paws','route')}
    counts={'snli':0,'paws':0,'route':0,'masked_targets':0}
    replay=dict.fromkeys(counts,0)
    for i in range(l.STEPS):
        n,s,rows,m=l.sample(rng,p)
        for name,z in [('snli',n),('paws',s),('route',rows)]:
            all_ids[name].update((q['source'],q['split'],q['index'],q['id']) if name!='route' else l.data.sentkey(q['text']) for q in z)
            counts[name]+=len(z)
            if i>=l.STEPS-l.REPLAY:replay[name]+=len(z)
        nt=sum(sum(x!=-100 for x in target) for _,target in m)
        counts['masked_targets']+=nt
        if i>=l.STEPS-l.REPLAY:replay['masked_targets']+=nt
    require(counts['snli']==3*l.STEPS and counts['paws']==2*l.STEPS and counts['route']==8*l.STEPS,'matched exposure')
    return dict(primary=counts,replay=replay,unique_primary={k:len(z) for k,z in all_ids.items()})
def main(parent,f65,f64,audit,audit_sha,local,retained,root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    rows=l.authenticate(audit,audit_sha,local,retained,f65,f64);p=l.pools(rows);root=pathlib.Path(root)
    hashes=v.verify_manifest(root)
    require(len(hashes)==14,'retained manifest count')
    f65=pathlib.Path(f65);f64=pathlib.Path(f64)
    p65,_,_=l.r65.restore(f65/'byte/checkpoint.pt','byte',6000)
    p64,_,_=l.r64.restore(f64/'attention/checkpoint.pt','attention',4000)
    for m,path in ((p65,f65/'byte/weights.safetensors'),(p64,f64/'attention/weights.safetensors')):
        require(equal(load_file(str(path)),m.state_dict()),'teacher binary');m.eval()
    slot,_=l.r65.old.parents(parent);base,base_inf=l.r66.evaluate(p65,slot);base64,base64_inf=l.r66.evaluate(p64,slot)
    frozen=json.loads((root/'frozen.json').read_text());require(base==frozen['f65'] and base64==frozen['f64'],'frozen reproduction')
    parity(base_inf,frozen['f65_inference']);parity(base64_inf,frozen['f64_inference'])
    frozen_cases=dict(f65=v66.raw_pipeline(p65,slot,base),f64=v66.raw_pipeline(p64,slot,base64))
    frozen_challenge=dict(f65=challenge.evaluate(p65,slot,base['threshold']),f64=challenge.evaluate(p64,slot,base64['threshold']))
    scope=l.scope(filehash(retained),hashlib.sha256(canonical(l.r66.training())).hexdigest(),audit_sha)
    scope_record=json.loads((root/'scope.json').read_text())
    require((scope_record['primary_updates'],scope_record['replay_updates'],scope_record['positions'],scope_record['positions_per_update'],scope_record['training_admission'])==(3*l.STEPS,3*l.REPLAY,3*(l.STEPS+l.REPLAY)*l.POSITIONS,l.POSITIONS,0),'scope resource binding')
    require(scope_record['scope']==scope and scope_record['corpus_manifest_sha256']==filehash(retained) and scope_record['audit_sha256']==audit_sha and scope_record['promotion'] is False,'scope record')
    ledger=json.loads((root/'ledger.json').read_text())
    with sqlite3.connect(root/'ledger.sqlite') as db:
        db.row_factory=sqlite3.Row;require(ledger==[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')],'SQLite reconciliation')
    entries={z['arm']:z for z in ledger}
    require(set(entries)=={'frozen',*l.ARMS} and all(z['status']=='complete' for z in ledger),'reservation identities')
    f=entries['frozen'];require(f['primary_updates']==f['replay_updates']==f['positions']==0 and math.isclose(f['cpu'],frozen['cpu_seconds'],rel_tol=0,abs_tol=1e-9),'frozen accounting')
    reports={}
    for arm in l.ARMS:
        d=root/arm;b=json.loads((d/'benchmark.json').read_text());z=entries[arm]
        require(b['scope']==scope and b['recovery_bit_exact'] and b['training_admission']==0 and b['promotion'] is False,'benchmark scope')
        require((b['primary_updates'],b['replay_updates'],b['positions'])==(l.STEPS,l.REPLAY,(l.STEPS+l.REPLAY)*l.POSITIONS),'accounting')
        require(all(z[k]==b[k] for k in ('primary_updates','replay_updates','positions')) and math.isclose(z['cpu'],b['cpu_seconds'],rel_tol=0,abs_tol=1e-9) and 0<=z['cpu']<=1200,'ledger binding')
        m,o,rng=l.restore(d/'checkpoint.pt',p65,arm,l.STEPS,scope)
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'weight equivalence')
        require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in m.state_dict().values()),'finite FP32')
        require(len(o.state_dict()['state'])==len(list(m.parameters())),'optimizer coverage')
        require(all(int(s['step'])==l.STEPS and all(torch.isfinite(t).all() for t in s.values() if torch.is_tensor(t)) for s in o.state_dict()['state'].values()),'optimizer step')
        q=random.Random(67002);exposure=exposures(q,p);require(q.getstate()==rng.getstate(),'sampler reconstruction')
        language=l.evaluate_language(m,rows);compare_language(language,b['language'])
        lp=l.natural_parity(m,rows)
        for k in lp:parity(lp[k],b['language_inference'][k])
        e,inf=l.r66.evaluate(m,slot);require(e==b['routing'],'route reproduction');parity(inf,b['inference'])
        q65=v.qualification(e,inf,base);q64=v.qualification(e,inf,base64);stress=challenge.evaluate(m,slot,e['threshold'])
        require(q65==b['qualification_f65'] and q64==b['qualification_f64'] and stress==b['challenge'],'retention and challenge')
        reports[arm]=dict(parameters=sum(t.numel() for t in m.parameters()),tensors=len(m.state_dict()),optimizer_states=len(o.state_dict()['state']),route_cases=v66.raw_pipeline(m,slot,e),language={k:{x:y for x,y in z.items() if x!='predictions'} for k,z in language.items()},language_cases=sum(z['count'] for z in language.values()),language_inference=lp,route_inference=inf,exposures=exposure,qualification_f65=q65,qualification_f64=q64,challenge=stress,promotion=False)
    n=sum(z['primary_updates'] for z in ledger);replay=sum(z['replay_updates'] for z in ledger);pos=sum(z['positions'] for z in ledger);cpu=sum(z['cpu'] for z in ledger)
    require(n==3*l.STEPS and replay==3*l.REPLAY and pos==3*(l.STEPS+l.REPLAY)*l.POSITIONS<=l.CAP and 0<=cpu<=43200,'budget')
    pathlib.Path(out).write_text(json.dumps(dict(verified_hashes=len(hashes),reports=reports,frozen_route_cases=frozen_cases,frozen_challenge=frozen_challenge,primary_updates=n,replay_updates=replay,positions=pos,recorded_cpu_seconds=cpu,corpus_manifest_sha256=filehash(retained),optimizer_updates=0,training_admission=0,promotion='blocked'),indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
