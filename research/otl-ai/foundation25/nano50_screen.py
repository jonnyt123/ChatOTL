"""Supplement missing retained-text comparison records; never score models."""
import hashlib,json,pathlib,struct,subprocess,sys
from reconcile45 import ROOT,verify,words,write,digest

def main():
    root,work,out=map(pathlib.Path,sys.argv[1:]);work.mkdir(parents=True,exist_ok=False);out.mkdir(parents=True,exist_ok=False)
    panel=root/'foundation49/panel-output';verify(panel)
    rows=[json.loads(l) for l in (panel/'candidate-panel.jsonl').open()]
    assert len(rows)==len({r['id'] for r in rows})==512
    vocab={}
    with (work/'candidate.bin').open('wb') as f:
        for r in rows:
            w=words(r['text']);assert hashlib.sha256(' '.join(w).encode()).hexdigest()==r['normalized_sha256']
            assert hashlib.sha256(r['text'].encode()).hexdigest()==r['text_sha256']
            write(f,r['id'],[vocab.setdefault(k,len(vocab)+1) for k in w])
    q=root/'foundation45/quality-output';h=root/'foundation48/nano-rehearsal-output';verify(q);verify(h)
    residual=[json.loads(l) for l in (q/'remaining-official.jsonl').open()]
    blind=json.loads((h/'blind-review.json').read_text())
    assert len(residual)==705 and len(blind)==100 and all(len(x['outputs'])==3 for x in blind)
    # Explicit schema access avoids silently dropping completion fields or document text.
    sets={'narrative_documents':[r['text'] for r in residual],
          'rehearsal_prompts':[r['prompt'] for r in blind],
          'rehearsal_completions':[o['completion'] for r in blind for o in r['outputs']],
          'rehearsal_prompt_completion':[r['prompt']+'\n'+o['completion'] for r in blind for o in r['outputs']]}
    counts={};n=0
    with (work/'comparison.bin').open('wb') as f:
        for key,texts in sets.items():
            count=0
            for s in texts:
                w=words(s)
                if not w:continue
                n+=1;count+=1;write(f,n,[vocab.get(k,0) for k in w])
            counts[key]={'records':count,'empty':len(texts)-count}
    assert counts['narrative_documents']['records']==705 and counts['rehearsal_prompts']['records']==100 and counts['rehearsal_completions']['records']>0
    src=work/'audit.cpp';src.write_text((ROOT/'foundation25/diverse31.cpp').read_text().replace('../foundation13/audit.cpp',str(ROOT/'foundation13/audit.cpp')).replace('if(n!=2745123)',f'if(n!={n})'))
    exe=work/'audit';subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe),str(work/'candidate.bin'),str(work/'comparison.bin'),str(out/'rejected.txt')],check=True)
    bad={int(x) for x in (out/'rejected.txt').read_text().splitlines()};assert bad<={r['id'] for r in rows}
    report={'scope':'supplemental overlap screening only; not full historical clearance',
        'candidate_panel_sha256':digest(panel/'candidate-panel.jsonl'),'comparison_counts':counts,'total':n,
        'rejected_ids':sorted(bad),'surviving_passages':512-len(bad),'historical_clearance_complete':False,
        'independent_review':'pending','training_admission':0,'final_evaluation_admission':0,'promotion':'blocked'}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in sorted(out.iterdir())))
    print('NANO50_SUPPLEMENT',json.dumps(report),flush=True)
if __name__=='__main__':main()
