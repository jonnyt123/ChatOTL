"""Independent F66 audit; verify exact predictions, tensors, optimizer and accounting.
No optimizer updates or promotion. Auxiliary head diagnostics are held-out only."""
import json,pathlib,sys,random,math,sqlite3,torch
from safetensors.torch import load_file
import router66 as r
import challenge66 as challenge
import verify63_continuation as v
from model import canonical,require,equal
import copy60 as copy
import primitive61 as prior
def raw_pipeline(model,slot,e):
    count=0
    for panel in e['panels'].values():
        for j,z in enumerate(panel['cases']):
            symbols=''.join(chr(65+(j+i*3)%26) for i in range(2+j%7))
            text,tail=(z['text']+':'+','.join(symbols)).rsplit(':',1)
            require(all(len(x)==1 and 'A'<=x<='Z' for x in tail.split(',')),'operands')
            k=r.r.old.predict(r.r.old.probabilities(model,[dict(text=text)])[0],e['threshold'])
            actual,stop=('?','router_reject') if k==4 else copy.generate(slot,prior.PRIMS[k],''.join(tail.split(',')))[:2]
            require((k,actual,stop)==(z['route'],z['actual'],z['stop']),'raw pipeline')
            count+=1
    return count
@torch.inference_mode()
def auxiliary(m):
    m.eval();out={}
    rows=r.fixtures()
    for s in ('validation','lexical','template','combined'):
        selected=[z for z in rows if z['split']==s and z['label']<4]
        x,y=r.r.old.batch(selected);di=ca=both=0
        for a,b in zip(x.split(16),y.split(16)):
            _,d,c,*_=m.features(a)
            d=d.argmax(1).eq(b%2);c=c.argmax(1).eq(b//2)
            di+=int(d.sum());ca+=int(c.sum());both+=int((d&c).sum())
        out[s]=dict(count=len(selected),direction_exact=di,cardinality_exact=ca,both_exact=both)
    return out
def grouped_diagnostics(e,rows):
    """Require balanced complete groups; measure joint correctness, not just averages."""
    result={}
    for split in ('train','validation','lexical','template','combined'):
        selected=[x for x in rows if x['split']==split]
        panel=e['panels'][split];cases=panel['cases']
        require(len(selected)==len(cases),'panel cardinality')
        groups={};matrix=[[0]*5 for _ in range(5)]
        for row,case in zip(selected,cases):
            require(row['text']==case['text'] and row['label']==case['label'],'fixture identity')
            require(0<=case['route']<=4,'route bounds')
            matrix[case['label']][case['route']]+=1
            groups.setdefault(row['group'],[]).append(case)
        for g in groups.values():
            require([x['label'] for x in g]==[0,1,2,3,4,4,4,4],'balanced group')
        metrics=panel['calibrated'];valid=4*len(groups)
        require(metrics['valid']==metrics['invalid']==valid,'balanced panel')
        require(sum(matrix[i][i] for i in range(5))==metrics['exact'],'confusion exact')
        require(sum(matrix[4][:4])==metrics['false_accept'] and sum(matrix[i][4] for i in range(4))==metrics['false_reject'],'confusion reject')
        require(sum(matrix[i][j] for i in range(4) for j in range(4) if i!=j)==metrics['wrong_accepted'],'confusion wrong')
        result[split]=dict(groups=len(groups),all_four_valid_correct=sum(all(x['route']==x['label'] for x in g[:4]) for g in groups.values()),all_four_invalid_rejected=sum(all(x['route']==4 for x in g[4:]) for g in groups.values()),all_eight_correct=sum(all(x['route']==x['label'] for x in g) for g in groups.values()),all_eight_execution_exact=sum(all(x['exact'] for x in g) for g in groups.values()),confusion_matrix=matrix)
    return result
def parity_gate(inf):
    require(math.isfinite(inf['max_delta']) and inf['max_delta']>=0 and inf['count']>0,'parity bounds')
    require(inf['pass_gate']==(inf['max_delta']<=2e-5 and inf['agreement']==inf['count']),'parity threshold')
    return inf['pass_gate']
def main(parent,initial,audit,root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    verified=r.authenticate(audit,initial);root=pathlib.Path(root);initial=pathlib.Path(initial)
    hashes=v.verify_manifest(root);require(len(hashes)==15,'retained files')
    rows=r.fixtures();require((root/'fixtures.json').read_bytes()==canonical(rows),'fixtures')
    require((root/'concepts.json').read_bytes()==canonical(r.concept_rows()),'concept data')
    slot,_=r.r.old.parents(parent);p=r.pools()
    frozen,_,_=r.r.restore(initial/'byte/checkpoint.pt','byte',6000)
    require(equal(load_file(str(initial/'byte/weights.safetensors')),frozen.state_dict()),'frozen binary')
    base,base_inf=r.evaluate(frozen,slot);b=json.loads((root/'frozen.json').read_text())
    require(base==b['evaluation'] and parity_gate(base_inf)==parity_gate(b['inference']),'frozen reproduction')
    frozen_cases=raw_pipeline(frozen,slot,base)
    frozen_challenge=challenge.evaluate(frozen,slot,base['threshold'])
    ledger=json.loads((root/'ledger.json').read_text())
    with sqlite3.connect(root/'ledger.sqlite') as db:
        db.row_factory=sqlite3.Row
        require(ledger==[dict(x) for x in db.execute('SELECT * FROM work ORDER BY arm')],'ledger database')
    entries={z['arm']:z for z in ledger}
    require(set(entries)=={'frozen',*r.ARMS} and all(z['status']=='complete' for z in ledger),'reservations')
    z=entries['frozen'];require(z['primary_updates']==z['replay_updates']==z['positions']==0 and math.isclose(z['cpu'],b['cpu_seconds'],abs_tol=1e-9),'frozen accounting')
    reports={}
    for arm in r.ARMS:
        d=root/arm;b=json.loads((d/'benchmark.json').read_text());z=entries[arm]
        require(b['scope']==r.scope() and b['recovery_bit_exact'] and b['training_admission']==0,'scope')
        require((b['primary_updates'],b['replay_updates'],b['positions'])==(r.STEPS,r.REPLAY,(r.STEPS+r.REPLAY)*r.BATCH*r.WIDTH),'accounting')
        require(all(z[k]==b[k] for k in ('primary_updates','replay_updates','positions')) and math.isclose(z['cpu'],b['cpu_seconds'],rel_tol=0,abs_tol=1e-9) and 0<=z['cpu']<=1200,'ledger binding')
        m,o,rng=r.restore(d/'checkpoint.pt',arm,r.STEPS)
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'weights')
        require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in m.state_dict().values()),'FP32')
        require(len(o.state_dict()['state'])==len(list(m.parameters())),'optimizer count')
        require(all(int(s['step'])==r.STEPS and all(torch.isfinite(t).all() for t in s.values() if torch.is_tensor(t)) for s in o.state_dict()['state'].values()),'optimizer step')
        q=random.Random(66002)
        historical=concept_exposures=0;last=[]
        for step in range(r.STEPS):
            batch,aux=r.sample(q,p);h=sum(x.get('source')=='historical_train' for x in batch)
            historical+=h;concept_exposures+=len(aux)
            if step>=r.STEPS-r.REPLAY:last.append(h)
        require(concept_exposures==r.STEPS*r.CONCEPT_BATCH,'concept exposures')
        require(b['route_positions']==(r.STEPS+r.REPLAY)*r.ROUTE_BATCH*r.WIDTH and b['concept_positions']==(r.STEPS+r.REPLAY)*r.CONCEPT_BATCH*r.WIDTH and b['route_positions']+b['concept_positions']==b['positions'],'all position accounting')
        require(q.getstate()==rng.getstate(),'sampler')
        e,inf=r.evaluate(m,slot);qual=r.qualification(e,inf,base,verified)
        require(e==b['evaluation'] and parity_gate(inf)==parity_gate(b['inference']),'prediction reproduction')
        require(qual==b['qualification'],'qualification')
        stress=challenge.evaluate(m,slot,e['threshold'])
        reports[arm]=dict(challenge=stress,challenge_gate=stress['passed'],parameters=sum(t.numel() for t in m.parameters()),tensors=len(m.state_dict()),optimizer_states=len(o.state_dict()['state']),reproduced_cases=raw_pipeline(m,slot,e),evaluation=v.compact(e),inference=inf,qualification=qual,auxiliary=auxiliary(m),grouped=grouped_diagnostics(e,rows),historical_primary_exposures=historical,historical_replay_exposures=sum(last),concept_primary_exposures=concept_exposures,concept_replay_exposures=r.REPLAY*r.CONCEPT_BATCH,promotion=False)
    n=sum(z['primary_updates'] for z in ledger);replay=sum(z['replay_updates'] for z in ledger);pos=sum(z['positions'] for z in ledger);cpu=sum(z['cpu'] for z in ledger)
    require(n==18000 and replay==60 and pos==27740160 and 0<=cpu<=43200,'budget')
    a,b=r.training()
    pathlib.Path(out).write_text(json.dumps(dict(verified_hashes=len(hashes),reports=reports,frozen=dict(evaluation=v.compact(base),inference=base_inf,reproduced_cases=frozen_cases,grouped=grouped_diagnostics(base,rows),challenge=frozen_challenge),primary_updates=n,replay_updates=replay,positions=pos,recorded_cpu_seconds=cpu,reproduced_cases=sum(z['reproduced_cases'] for z in reports.values()),fresh_training_rows=len(a),historical_training_rows=len(b),concept_training_rows=sum(len(g) for g in r.concept_rows()),training_admission=0,optimizer_updates=0,promotion='blocked'),indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
