"""Fresh pinned official validation partitions and exact validation deduplication.
Selection remains the old selection split; these new IDs are never used to select a checkpoint.
"""
import hashlib,json,pathlib,random,struct,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation15'))
sys.path.insert(0,str(ROOT/'foundation13'));import resume_control as rc
from prepare import acquire,segments,words
tc=rc.tc
def fresh(root,tok):
    root.mkdir(parents=True,exist_ok=False)
    src=acquire('valid',root);rows=[];vocab={};seen=set();total=0
    with (root/'valid.bin').open('wb') as f:
        for i,part in segments(src):
            if not part.strip():continue
            text=part.decode('utf-8');w=words(text);h=hashlib.sha256(' '.join(w).encode()).digest()
            assert w and h not in seen;seen.add(h)
            ids=[vocab.setdefault(x,len(vocab)+1) for x in w];total+=len(ids)
            f.write(struct.pack('<II',i,len(ids)));f.write(struct.pack(f'<{len(ids)}I',*ids))
            rows.append({'id':i,'text':'\n'.join(l.strip() for l in text.splitlines() if l.strip())})
    assert len(rows)==27630 and total==4409699
    (root/'empty.bin').touch()
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror',str(ROOT/'foundation13/audit.cpp'),'-o',str(root/'audit')],check=True)
    subprocess.run([str(root/'audit'),str(root/'valid.bin'),str(root/'empty.bin'),'0',str(root/'empty-reject.tsv'),'0',str(root/'valid-rejected.txt')],check=True)
    rejects={int(x) for x in (root/'valid-rejected.txt').read_text().splitlines()}
    assert len(rejects)==15
    eligible=[x for x in rows if x['id']>=1024 and x['id'] not in rejects]
    # Separate widely sampled fresh holdout; not used to select stages.
    old={r['id'] for r in random.Random(160041).sample(eligible,512)}
    # Reconstruct the exact Foundation16 source-QA pool, in upstream order.
    oldpool={r['id'] for r in random.Random(160057).sample([r for r in eligible if r['id'] not in old],4096)}
    candidates=[r for r in eligible if r['id'] not in old|oldpool]
    previous={r['id'] for r in random.Random(170041).sample(candidates,768)}
    prev18={r['id'] for r in random.Random(180041).sample([r for r in candidates if r['id'] not in previous],1024)}
    remaining=[r for r in candidates if r['id'] not in previous|prev18]
    prev19={r['id'] for r in random.Random(190041).sample(remaining,2048)}
    prior_pool=[r for r in remaining if r['id'] not in prev19]
    prior_long=set()
    for minimum,limit in ((768,1024),(1536,512)):
        scan=prior_pool.copy();random.Random(190768+minimum).shuffle(scan);n=0
        for r in scan:
            if len(tok.encode(r['text']))+2>minimum:
                prior_long.add(r['id']);n+=1
                if n==limit:break
    candidates=[r for r in prior_pool if r['id'] not in prior_long]
    prev20={r['id'] for r in random.Random(200041).sample(candidates,2048)}
    candidates=[r for r in candidates if r['id'] not in prev20]
    prev21={r['id'] for r in random.Random(210041).sample(candidates,2048)}
    candidates=[r for r in candidates if r['id'] not in prev21]
    prev22={r['id'] for r in random.Random(220041).sample(candidates,2048)}
    candidates=[r for r in candidates if r['id'] not in prev22]
    prev23={r['id'] for r in random.Random(230041).sample(candidates,2048)}
    candidates=[r for r in candidates if r['id'] not in prev23]
    prev24={r['id'] for r in random.Random(240041).sample(candidates,2048)}
    candidates=[r for r in candidates if r['id'] not in prev24]
    prev25={r['id'] for r in random.Random(250041).sample(candidates,2048)}
    candidates=[r for r in candidates if r['id'] not in prev25]
    prev29={r['id'] for r in random.Random(290041).sample(candidates,2048)}
    candidates=[r for r in candidates if r['id'] not in prev29]
    prev30={r['id'] for r in random.Random(300041).sample(candidates,1024)}
    candidates=[r for r in candidates if r['id'] not in prev30]
    assert len(candidates)>=512
    prev31={r['id'] for r in random.Random(310041).sample(candidates,512)}
    candidates=[r for r in candidates if r['id'] not in prev31]
    assert len(candidates)>=256
    chosen=sorted(random.Random(330041).sample(candidates,min(512,len(candidates))),key=lambda x:x['id'])
    # Official fresh pool is finite. Reuse the frozen F33 regression panel explicitly.
    assert not {r['id'] for r in chosen}&prev31
    assert not {r['id'] for r in chosen}&prev30
    assert not {r['id'] for r in chosen}&prev29
    assert not {r['id'] for r in chosen}&prev25
    assert not {r['id'] for r in chosen}&prev24
    assert not {r['id'] for r in chosen}&prev23
    assert not {r['id'] for r in chosen}&prev22
    assert not {r['id'] for r in chosen}&prev21
    assert not {r['id'] for r in chosen}&prev20
    assert not {r['id'] for r in chosen}&(prev19|prior_long)
    assert not {r['id'] for r in chosen}&prev18
    (root/'remaining.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in candidates if r['id'] not in {x['id'] for x in chosen}),encoding='utf-8')
    assert not {r['id'] for r in chosen}&previous
    assert not {r['id'] for r in chosen}&(old|oldpool)
    raw=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in chosen).encode()
    (root/'fresh.jsonl').write_bytes(raw)
    meta={'documents':len(chosen),'source_sha256':rc.digest(src),'validation_reject_ids':sorted(rejects),'selected_ids':[r['id'] for r in chosen],'jsonl_sha256':hashlib.sha256(raw).hexdigest(),'scope':'reused frozen Foundation33 regression panel; not a new independent holdout or historical corpus clearance'}
    print('FRESH_HOLDOUT',json.dumps(meta),flush=True)
    return (tc.encode(tok,chosen),chosen),meta
