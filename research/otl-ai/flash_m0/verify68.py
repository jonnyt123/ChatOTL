"""Independent Foundation68 audit: no optimizer updates or promotion."""
import json,math,pathlib,sqlite3,sys,collections,torch
from safetensors.torch import load_file
import language68 as l
import verify67 as a67
import verify66 as a66
import verify63_continuation as v
from model import canonical,require,equal
from ledger54 import filehash
def compare(actual,retained):
    a67.compare_language(actual['language'],retained['language'])
    for k in ('additional','routing','challenge'):
        require(actual[k]==retained[k],'exact reproduction '+k)
    for k in ('language_inference','additional_inference'):
        require(set(actual[k])==set(retained[k]),'parity panels')
        for name in actual[k]:a67.parity(actual[k][name],retained[k][name])
    a67.parity(actual['inference'],retained['inference'])
def reconcile_predictions(rows,result):
    """Independently bind every prediction to its official source row and label."""
    panels={**result['language'],**result['additional']}
    expected={k for k in rows if not k.endswith('/train')}
    require(set(panels)==expected,'held-out panel coverage')
    summary={}
    for key,panel in panels.items():
        selected=rows[key];pred=panel['predictions']
        n=2 if key.startswith(('paws/','hans/')) else 3
        require(len(selected)==len(pred)==panel['count'],'prediction cardinality '+key)
        require(len({z['index'] for z in selected})==len(selected),'source row uniqueness '+key)
        matrix=[[0]*n for _ in range(n)];groups={}
        for row,case in zip(selected,pred):
            y=row['label'];k=case['prediction']
            require(case['index']==row['index'] and case['label']==y,'source identity '+key)
            require(type(y) is int and type(k) is int and 0<=y<n and 0<=k<n,'class bounds '+key)
            matrix[y][k]+=1
            if key in result['additional']:
                name=(row.get('genre','') or 'hans')+'/'+l.overlap(row)+'/'+str(y)
                g=groups.setdefault(name,dict(count=0,exact=0));g['count']+=1;g['exact']+=int(y==k)
        exact=sum(matrix[i][i] for i in range(n))
        require(matrix==panel['confusion'] and exact==panel['exact'],'confusion reconciliation '+key)
        if key in result['additional']:require(groups==panel['groups'],'diagnostic group reconciliation '+key)
        summary[key]=dict(count=len(pred),exact=exact,confusion=matrix)
    return summary
def exposures(p):
    total=collections.Counter();replay=collections.Counter();seen=collections.defaultdict(set);hashes=[]
    import hashlib
    for step in range(l.STEPS):
        n,s,r,m=l.sample(p,step);digest=hashlib.sha256(canonical([n,s,r,m])).hexdigest();hashes.append(digest)
        for z in n+s:
            name=z['source'];total[name]+=1;seen[name].add((z['source'],z['split'],z['index'],z['id']))
            if step>=l.STEPS-l.REPLAY:replay[name]+=1
        total['route']+=len(r);seen['route'].update(l.data.c.sentkey(z['text']) for z in r)
        targets=sum(sum(x!=-100 for x in t) for _,t in m);total['masked_targets']+=targets
        if step>=l.STEPS-l.REPLAY:replay['route']+=len(r);replay['masked_targets']+=targets
    require(total['snli']==total['mnli']==3*l.STEPS and total['paws']==2*l.STEPS and total['route']==8*l.STEPS,'sample totals')
    require(all(len(seen[s])==sum(min(l.STEPS,len(z)) for z in p[s]) for s in ('snli','mnli','paws')),'distinct coverage')
    return dict(primary=dict(total),replay=dict(replay),unique_primary={k:len(z) for k,z in seen.items()},reconstructed_schedule_sha256=hashlib.sha256(canonical(hashes)).hexdigest())
def main(parent,f65,f64,audit67,learn67,oldlocal,oldpin,newlocal,newpin,audit66,root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    rows,p67,teachers=l.authenticate(f65,f64,audit67,learn67,oldlocal,oldpin,newlocal,newpin,audit66);p=l.pools(rows)
    root=pathlib.Path(root);hashes=v.verify_manifest(root);require(len(hashes)==14,'retained files')
    sh=l.scope(newpin);scope=json.loads((root/'scope.json').read_text())
    require(scope==dict(scope=sh,manifest_sha256=filehash(newpin),primary_updates=3*l.STEPS,replay_updates=3*l.REPLAY,positions=3*(l.STEPS+l.REPLAY)*l.POSITIONS,training_admission=0,promotion=False),'scope')
    slot,_=l.l.r65.old.parents(parent)
    frozen=json.loads((root/'frozen.json').read_text());base=l.evaluate(p67,rows,slot);compare(base,frozen['base']);frozen_predictions=reconcile_predictions(rows,base)
    e65,i65=l.l.r66.evaluate(teachers[0],slot);e64,i64=l.l.r66.evaluate(teachers[1],slot)
    require(e65==frozen['f65'] and e64==frozen['f64'],'historical frozen reproduction');a67.parity(i65,frozen['f65_inference']);a67.parity(i64,frozen['f64_inference'])
    frozen_cases=dict(f67=a66.raw_pipeline(p67,slot,base['routing']),f65=a66.raw_pipeline(teachers[0],slot,e65),f64=a66.raw_pipeline(teachers[1],slot,e64))
    ledger=json.loads((root/'ledger.json').read_text())
    with sqlite3.connect(root/'ledger.sqlite') as db:
        db.row_factory=sqlite3.Row;require(ledger==[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')],'SQLite reconciliation')
    entries={z['arm']:z for z in ledger};require(set(entries)=={'frozen',*l.ARMS} and all(z['status']=='complete' for z in ledger),'ledger identities')
    f=entries['frozen'];require(f['primary_updates']==f['replay_updates']==f['positions']==0 and math.isclose(f['cpu'],frozen['cpu_seconds'],rel_tol=0,abs_tol=1e-9),'frozen CPU')
    exposure=exposures(p);reports={}
    for arm in l.ARMS:
        d=root/arm;b=json.loads((d/'benchmark.json').read_text());z=entries[arm]
        require(b['scope']==sh and b['arm']==arm and b['recovery_bit_exact'] and b['training_admission']==0 and b['promotion'] is False,'benchmark scope')
        require((b['primary_updates'],b['replay_updates'],b['positions'])==(l.STEPS,l.REPLAY,(l.STEPS+l.REPLAY)*l.POSITIONS),'workload')
        require(all(z[k]==b[k] for k in ('primary_updates','replay_updates','positions')) and math.isclose(z['cpu'],b['cpu_seconds'],rel_tol=0,abs_tol=1e-9) and 0<=z['cpu']<=1200,'CPU and ledger')
        m,o=l.restore(d/'checkpoint.pt',p67,arm,l.STEPS,sh)
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in m.state_dict().values()),'finite FP32')
        require(len(o.state_dict()['state'])==len(list(m.parameters())),'optimizer coverage')
        require(all(int(s['step'])==l.STEPS and all(torch.isfinite(t).all() for t in s.values() if torch.is_tensor(t)) for s in o.state_dict()['state'].values()),'optimizer step')
        r=l.evaluate(m,rows,slot);compare(r,b);prediction_reconciliation=reconcile_predictions(rows,r)
        for name,e in [('f65',e65),('f64',e64),('f67',base['routing'])]:
            require(v.qualification(r['routing'],r['inference'],e)==b['qualification_'+name],'historical qualification')
        require(l.natural_retention(r,base)==b['natural_retention'],'natural retention')
        reports[arm]=dict(prediction_reconciliation=prediction_reconciliation,parameters=sum(t.numel() for t in m.parameters()),tensors=len(m.state_dict()),optimizer_states=len(o.state_dict()['state']),route_cases=a66.raw_pipeline(m,slot,r['routing']),natural_cases=sum(z['count'] for z in r['language'].values())+sum(z['count'] for z in r['additional'].values()),language={k:{a:b for a,b in z.items() if a!='predictions'} for k,z in r['language'].items()},additional={k:{a:b for a,b in z.items() if a!='predictions'} for k,z in r['additional'].items()},language_inference=r['language_inference'],additional_inference=r['additional_inference'],route_inference=r['inference'],qualification_f65=b['qualification_f65'],qualification_f64=b['qualification_f64'],qualification_f67=b['qualification_f67'],natural_retention=b['natural_retention'],challenge=r['challenge'],promotion=False)
    n=sum(z['primary_updates'] for z in ledger);replay=sum(z['replay_updates'] for z in ledger);pos=sum(z['positions'] for z in ledger);cpu=sum(z['cpu'] for z in ledger)
    require(n==3*l.STEPS and replay==3*l.REPLAY and pos==3*(l.STEPS+l.REPLAY)*l.POSITIONS<=l.CAP and 0<=cpu<=43200,'budget')
    pathlib.Path(out).write_text(json.dumps(dict(verified_hashes=len(hashes),reports=reports,frozen_prediction_reconciliation=frozen_predictions,frozen_route_cases=frozen_cases,frozen_language={k:{a:b for a,b in z.items() if a!='predictions'} for k,z in base['language'].items()},frozen_additional={k:{a:b for a,b in z.items() if a!='predictions'} for k,z in base['additional'].items()},reconstructed_exposures_per_arm=exposure,primary_updates=n,replay_updates=replay,positions=pos,recorded_cpu_seconds=cpu,manifest_sha256=filehash(newpin),optimizer_updates=0,training_admission=0,promotion='blocked'),indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
