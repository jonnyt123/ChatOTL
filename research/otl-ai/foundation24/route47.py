"""Explicit task-conditioned routing between frozen identifier extractors.
Task is an API input, not inferred from natural language. No model training.
Select each non-copy route on separate synthetic selection examples only.
"""
import json,pathlib,random,sys
import torch
from safetensors.torch import load_file
from span41 import BalancedSpan,BoundedSpan,span_assess,span_row,tc,rc,t
def verify(root):
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
def load(root,cls,step):
    verify(root);tc.Model=cls;m,o,r,s=tc.load_checkpoint(root/f'byte-step{step}.pt');assert s==step
    assert tc.state_equal(m.state_dict(),load_file(str(root/'byte-fp32.safetensors')))
    return m,rc.verify_quant(m,root/'byte-int8.safetensors')
def fixtures(seed,count,held,blocked,answers):
    rng=random.Random(seed);rows=[];used=set(blocked);seen=set(answers)
    def code():return ''.join(rng.choice('abcdefghijklmnopqrstuvwxyz0123456789') for _ in range(rng.randrange(7,14)))
    for task in range(4):
        n=0
        while n<count:
            a,b,c=[code() for _ in range(3)];vals=[a,b,c];j=rng.randrange(3);sep=rng.choice((' | ',' / ',' ; '));ls=sep.join(vals)
            if held:
                forms=[(f'Transcribe the single identifier from this notice: ({a}). No punctuation.',a),
                       (f'An ordered register contains [{ls}]. Which identifier occupies slot {j+1}?',vals[j]),
                       (f'The assignments are X:{a}, Y:{b}, Z:{c}. Transcribe the value assigned to {["X","Y","Z"][j]}.',vals[j]),
                       (f'An ordered register reads [{ls}]. Transcribe the identifier with one entry on either side.',b)]
            else:
                forms=[(f'Identifier enclosed in braces: {{{a}}}. Reproduce it alone.',a),
                       (f'Register {ls}. Give the identifier numbered {j+1}.',vals[j]),
                       (f'Labels M={a}, N={b}, O={c}. Return the value labelled {["M","N","O"][j]}.',vals[j]),
                       (f'List of identifiers: {ls}. Output the central entry only.',b)]
            prompt,answer=forms[task];row={'prompt':prompt+'\nAnswer:','answer':answer,'kind':'route47','task':task};key=t.norm(row['prompt'])
            if key in used or answer in seen or span_row(row) is None:continue
            used.add(key);seen.add(answer);rows.append(row);n+=1
    return rows
def combine(a,b,route):
    assert len(a['cases'])==len(b['cases']);rows=[]
    for x,y in zip(a['cases'],b['cases']):
        assert x['prompt']==y['prompt'] and x['answer']==y['answer'] and x['task']==y['task']
        rows.append(x if route[str(x['task'])]=='bounded' else y)
    return {'total':len(rows),'exact':sum(v['exact'] for v in rows),'by_task':{str(k):{'total':sum(v['task']==k for v in rows),'exact':sum(v['task']==k and v['exact'] for v in rows)} for k in range(4)},'cases':rows}
def main():
    bounded,balanced,older,original,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=False);torch.set_num_threads(4);tc.CONTEXT=96
    a,aq=load(bounded,BoundedSpan,166640);b,bq=load(balanced,BalancedSpan,172640)
    for d in (older,original):verify(d)
    tests={k:[v for v in x['cases'] if v.get('task') in range(4)] for k,x in json.loads((balanced/'benchmark.json').read_text())['tests'].items()};tests={k:v for k,v in tests.items() if v}
    prior=[]
    for root,name in ((original,'training.jsonl'),(older,'new-training.jsonl'),(bounded,'new-training.jsonl'),(balanced,'training.jsonl'),(balanced,'selection.jsonl')):
        prior.extend(t.read_jsonl(root/name))
    prior.extend(v for rows in tests.values() for v in rows)
    blocked={t.norm(v['prompt']) for v in prior};answers={v['answer'] for v in prior}
    selection=fixtures(470073,128,False,blocked,answers)
    blocked.update(t.norm(v['prompt']) for v in selection);answers.update(v['answer'] for v in selection)
    held=fixtures(470074,256,True,blocked,answers);assert len(selection)==512 and len(held)==1024
    sa,sb=span_assess(a,selection),span_assess(b,selection)
    route={'0':'bounded'}
    for k in ('1','2','3'):route[k]='balanced' if sb['by_task'][k]['exact']>sa['by_task'][k]['exact'] else 'bounded'
    tests['fresh47']=held
    result={}
    for k,rows in tests.items():
        p,q=span_assess(a,rows),span_assess(b,rows);pq,qq=span_assess(aq,rows),span_assess(bq,rows)
        result[k]={'bounded':p,'balanced':q,'routed':combine(p,q,route),'routed_int8':combine(pq,qq,route)}
    report={'scope':'explicit task API, no learned intent routing; new authored synthetic forms only; no training or promotion','actual_updates':0,'route':route,'selection':{'bounded':sa,'balanced':sb},'tests':result,'promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'selection.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in selection))
    (out/'fresh47.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in held))
    (out/'SHA256SUMS').write_text(''.join(f'{rc.digest(p)}  {p.name}\n' for p in sorted(out.iterdir())))
    print('F47_ROUTE_RESULT',json.dumps({'route':route,'selection':{k:{a:b for a,b in v.items() if a!='cases'} for k,v in report['selection'].items()},'tests':{k:{a:{x:y for x,y in b.items() if x!='cases'} for a,b in v.items()} for k,v in result.items()}}),flush=True)
if __name__=='__main__':main()
