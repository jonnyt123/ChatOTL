"""Frozen Nano final-test input preparation. No weights loaded or scores computed.
Passage candidates must be separately cleared before any final-gate use.
"""
import hashlib,json,pathlib,random,sys
def pairs(rows,docs,count=256):
    eligible=[(r,list(d[1:97])) for r,d in zip(rows,docs) if len(d)>=97]
    if len(eligible)<count:raise ValueError('insufficient 96-token passage candidates')
    rng=random.Random(490121);rng.shuffle(eligible);out=[]
    for r,a in eligible:
        swapped=a[24:48]+a[:24]+a[48:]
        if swapped==a:continue
        # Distinct source edition and distinct prefix; same 24 target tokens.
        donors=[(s,b) for s,b in eligible if s['source_book']!=r['source_book'] and b[:48]!=a[:48]]
        if not donors:continue
        s,b=rng.choice(donors);unrelated=b[:48]+a[48:]
        assert a[48:]==swapped[48:]==unrelated[48:]
        assert len(a)==len(swapped)==len(unrelated)==96
        out.append({'id':r['id'],'source_book':r['source_book'],'donor_id':s['id'],'donor_book':s['source_book'],
                    'ordered':a,'shuffled':swapped,'unrelated':unrelated,'target_start':72})
        if len(out)==count:break
    if len(out)!=count:raise ValueError('insufficient valid distinct narrative triplets')
    return out

def main():
    from nano48 import tc,rc,ROOT,verify,sha
    panel,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);verify(panel)
    meta=json.loads((panel/'manifest.json').read_text())
    assert meta['training_admission']==meta['final_evaluation_admission']==0
    rows=[json.loads(l) for l in (panel/'candidate-panel.jsonl').open()]
    assert len(rows)==len({r['normalized_sha256'] for r in rows})==512
    for r in rows:assert hashlib.sha256(r['text'].encode()).hexdigest()==r['text_sha256']
    tokenizer=ROOT/'foundation12/tokenizer-extension.json'
    tok=tc.bpe_class()(rc.read(tokenizer,rc.NEW_SHA));docs=tc.encode(tok,rows)
    triplets=pairs(rows,docs)
    prompts=json.loads((ROOT/'foundation25/nano49-prompt-candidates.json').read_text())['prompts']
    assert len(prompts)==len({p['id'] for p in prompts})==len({p['prompt'] for p in prompts})==100
    # Preserve prompt list and score-free triplets, not model outputs.
    (out/'narrative-candidates.json').write_text(json.dumps(triplets,indent=2)+'\n')
    (out/'generation-candidates.json').write_text(json.dumps(prompts,indent=2)+'\n')
    report={'scope':'input preparation only; not approved final tests','passages':len(rows),'narrative_triplets':len(triplets),'generation_prompts':len(prompts),
            'panel_sha256':sha(panel/'candidate-panel.jsonl'),'tokenizer_sha256':sha(tokenizer),'final_evaluation_admission':0,
            'human_review_required':True,'scores_computed':False,'actual_updates':0,'promotion':'blocked'}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir())))
    print('NANO49_INPUT_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
