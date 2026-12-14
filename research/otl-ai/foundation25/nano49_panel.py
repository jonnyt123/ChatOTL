"""Post-freeze, public-domain passage candidates. Never admit to training or credit as
final tests until independently reviewed for rights, history, and scope.
"""
import hashlib,json,pathlib,re,struct,subprocess,sys,random
from diverse43 import fetch,words,acquire,segments,write,digest,ROOT
from reconcile45 import cases
SPECS=((1825,'The Adventures of Reddy Fox'),(14375,'The Adventures of Grandfather Frog'),
       (21015,'The Adventures of Jimmy Skunk'),(46866,'The Adventures of Peter Cottontail'),
       (46951,'The Adventures of Bobby Coon'),(22816,'The Adventures of Buster Bear'),
       (46952,'The Adventures of Old Man Coyote'),(2493,'The Adventures of Paddy the Beaver'),
       (12630,'The Adventures of Old Mr. Toad'),(5844,'The Adventures of Johnny Chuck'))
def main():
    root,work,out=map(pathlib.Path,sys.argv[1:]);work.mkdir(parents=True,exist_ok=False);out.mkdir(parents=True,exist_ok=False)
    seen=set();rows=[];sources=[];vocab={}
    # The known fifteen-edition pool has already been examined and is not fresh.
    old=root/'foundation43/diverse-output'
    for line in (old/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and digest(old/n)==h
    oldmeta=json.loads((old/'manifest.json').read_text())
    assert not {n for n,_ in SPECS}&{s['id'] for s in oldmeta['sources']}
    for book,title in SPECS:
        landing=f'https://www.gutenberg.org/ebooks/{book}'
        meta=fetch(landing);assert re.search(rb'Public domain in the USA',meta,re.I),book
        assert title.casefold().encode() in meta.lower() and b'burgess' in meta.lower(),book
        url=f'https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt'
        raw=fetch(url);text=raw.decode('utf-8-sig').replace('\r\n','\n')
        start=re.search(r'(?im)^\*\*\* START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$',text)
        end=re.search(r'(?im)^\*\*\* END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$',text)
        assert start and end and start.end()<end.start(),book
        body=text[start.end():end.start()].strip()
        assert len(words(body))>8000,book
        # Nonoverlapping passages from paragraph blocks; skip headings and boilerplate.
        parts=re.split(r'\n\s*\n',body);buf=[];size=0;before=len(rows)
        def emit():
            nonlocal buf,size
            s='\n\n'.join(buf).strip();buf=[];size=0;w=words(s)
            if not 65<=len(w)<=240 or len(re.findall(r'[.!?](?:["\']|\s|$)',s))<2:return
            h=hashlib.sha256(' '.join(w).encode()).hexdigest()
            if h in seen:return
            seen.add(h);rows.append({'id':len(rows)+1,'source_book':book,'text':s,'normalized_sha256':h,'text_sha256':hashlib.sha256(s.encode()).hexdigest()})
        for para in parts:
            para=para.strip();n=len(words(para))
            if n<12 or n>240 or not re.search(r'[.!?]',para):
                if buf:emit()
                continue
            if size+n>220:emit()
            buf.append(para);size+=n
            if size>=120:emit()
        if buf:emit()
        (out/f'pg{book}.txt').write_bytes(raw);(out/f'pg{book}-metadata.html').write_bytes(meta)
        sources.append({'id':book,'title':title,'author':'Thornton W. Burgess (1874–1965)','edition_url':url,'metadata_url':landing,
            'rights':'Edition metadata says public domain in the USA; text only; other jurisdictions and historical clearance pending',
            'source_sha256':digest(out/f'pg{book}.txt'),'metadata_sha256':digest(out/f'pg{book}-metadata.html'),'passages':len(rows)-before})
    assert len(rows)>=512
    with (work/'candidate.bin').open('wb') as f:
        for r in rows:write(f,r['id'],[vocab.setdefault(w,len(vocab)+1) for w in words(r['text'])])
    total=0;counts={}
    with (work/'source.bin').open('wb') as f:
        for split in ('valid','train'):
            src=acquire(split,work);unique=set();n=0
            for i,part in segments(src):
                if not part.strip() or (split=='train' and i==569570):continue
                w=words(part.decode('utf-8'))
                if not w:continue
                h=hashlib.sha256(' '.join(w).encode()).digest()
                if h in unique:continue
                unique.add(h);total+=1;n+=1;write(f,total,[vocab.get(k,0) for k in w])
            assert n=={'valid':27630,'train':2717493}[split];counts[split]=n
        assert total==2745123
        # Also screen against the actual retained known quarantine and earlier evaluation material.
        oldrows=[json.loads(l) for l in (old/'candidate.jsonl').open()]
        for r in oldrows:
            total+=1;write(f,total,[vocab.get(k,0) for k in words(r['text'])])
        counts['prior_quarantine']=len(oldrows)
        for path in ('foundation45/quality-output','foundation47/route-output','foundation48/nano-rehearsal-output'):
            d=root/path
            for line in (d/'SHA256SUMS').read_text().splitlines():
                h,n=line.split('  ',1);assert pathlib.Path(n).name==n and digest(d/n)==h
            n=0
            for s in cases(json.loads((d/'benchmark.json').read_text())):
                w=words(s)
                if not w:continue
                total+=1;n+=1;write(f,total,[vocab.get(k,0) for k in w])
            counts[path]=n
    cpp=(ROOT/'foundation25/diverse31.cpp').read_text().replace('../foundation13/audit.cpp',str(ROOT/'foundation13/audit.cpp')).replace('if(n!=2745123)',f'if(n!={total})')
    src=work/'audit.cpp';src.write_text(cpp);exe=work/'audit'
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe),str(work/'candidate.bin'),str(work/'source.bin'),str(out/'rejected.txt')],check=True)
    bad={int(x) for x in (out/'rejected.txt').read_text().splitlines()};assert bad<={r['id'] for r in rows}
    good=[r for r in rows if r['id'] not in bad]
    # Select without any model scoring; round-robin across books and seeded within-book order.
    rng=random.Random(490119);groups=[]
    for book,_ in SPECS:
        g=[r for r in good if r['source_book']==book];rng.shuffle(g);groups.append(g)
    chosen=[]
    while len(chosen)<512 and any(groups):
        for g in groups:
            if g and len(chosen)<512:chosen.append(g.pop())
    assert len(chosen)==512
    (out/'candidate-panel.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chosen))
    report={'scope':'post-freeze public-domain passage candidates, not 512 independent works; no final gate credit; no scoring or training',
        'sources':sources,'initial_passages':len(rows),'screened_passages':len(good),'selected_passages':len(chosen),
        'selected_per_book':{str(b):sum(r['source_book']==b for r in chosen) for b,_ in SPECS},
        'comparison_counts':counts,'total_comparison_records':total,'exact_passage_words':32,'near_duplicate_jaccard':.8,'shingle_words':5,
        'historical_clearance_complete':False,'all_previous_evaluation_records_cleared':False,'independent_review':'pending',
        'training_admission':0,'final_evaluation_admission':0,'promotion':'blocked'}
    (out/'manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in sorted(out.iterdir())))
    print('NANO49_PANEL_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
