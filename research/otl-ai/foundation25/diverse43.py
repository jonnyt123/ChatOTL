"""Public-domain edition acquisition and candidate-only cross-corpus screening."""
import hashlib,json,pathlib,re,struct,subprocess,sys,urllib.request,shutil
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation12'))
from prepare import acquire,segments,words
sys.path.insert(0,str(ROOT/'foundation13'))
from count_and_shard import tokenizer,counter
SPECS=((50864,'A Story of the Telegraph','John Murray',None,1935),
       (22598,'The story of the first trans-continental railroad','William Francis Bailey',None,None),
       (46105,'The Story of the Atlantic Cable','Charles Bright',None,1937))
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(url):
    req=urllib.request.Request(url,headers={'User-Agent':'ChatOTL research corpus audit (public domain)'})
    with urllib.request.urlopen(req,timeout=60) as response:
        data=response.read(10000001)
        if len(data)>10000000:raise ValueError('source too large')
        return data
def write(f,i,ids):
    f.write(struct.pack('<II',i,len(ids)));f.write(struct.pack(f'<{len(ids)}I',*ids))
def main():
    parent,work,out=map(pathlib.Path,sys.argv[1:]);work.mkdir(parents=True,exist_ok=False);out.mkdir(parents=True,exist_ok=False)
    a,b=tokenizer();c0,c1=counter(a),counter(b)
    for line in (parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and digest(parent/n)==h
    previous=json.loads((parent/'manifest.json').read_text());assert previous['training_admission']==0
    sources=previous['sources'];rows=[json.loads(l) for l in (parent/'candidate.jsonl').open(encoding='utf-8')];vocab={};seen={r['normalized_sha256'] for r in rows}
    assert len(rows)==len(seen)==2253 and [r['id'] for r in rows]==list(range(1,2254))
    for source in sources:
        for name,sha in ((f"pg{source['id']}.txt",source['source_sha256']),(f"pg{source['id']}-metadata.html",source['metadata_sha256'])):
            assert digest(parent/name)==sha;shutil.copyfile(parent/name,out/name)
    for book,title,author,year,death in SPECS:
        landing=f'https://www.gutenberg.org/ebooks/{book}'
        meta=fetch(landing);assert re.search(rb'Public domain in the USA',meta,re.I),book
        assert str(book).encode() in meta and title.casefold().encode() in meta.lower(),book
        assert all(part.casefold().encode() in meta.lower() for part in re.findall(r'[A-Za-z]+',author) if len(part)>1),book
        url=f'https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt'
        raw=fetch(url);text=raw.decode('utf-8-sig').replace('\r\n','\n')
        start=re.search(r'(?im)^\*\*\* START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$',text)
        end=re.search(r'(?im)^\*\*\* END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$',text)
        assert start and end and start.end()<end.start(),book
        body=text[start.end():end.start()].strip()
        assert len(words(body))>10000
        # Preserve original textual content; segment by paragraphs for candidate comparison.
        parts=re.split(r'\n\s*\n',body);buf=[];size=0;segments_count=0
        def emit():
            nonlocal buf,size,segments_count
            s='\n\n'.join(buf).strip();w=words(s);buf=[];size=0
            if len(w)<32:return
            h=hashlib.sha256(' '.join(w).encode()).hexdigest()
            if h in seen:return
            seen.add(h);segments_count+=1
            rows.append({'id':len(rows)+1,'source_book':book,'segment':segments_count,'text':s,'normalized_sha256':h,'text_sha256':hashlib.sha256(s.encode()).hexdigest(),'tokens_772':c0(s),'tokens_1028':c1(s)})
        for para in parts:
            para=para.strip()
            if not para:continue
            count=len(words(para))
            if size>=160 and size+count>320:emit()
            buf.append(para);size+=count
            if size>=320:emit()
        if buf:emit()
        path=out/f'pg{book}.txt';path.write_bytes(raw)
        (out/f'pg{book}-metadata.html').write_bytes(meta)
        sources.append({'id':book,'title':title,'author':author,'original_publication_year':year,'author_death_year':death,'edition_url':url,'metadata_url':landing,'copyright_status':'Public domain in the USA, verified from edition metadata','source_sha256':digest(path),'metadata_sha256':hashlib.sha256(meta).hexdigest(),'words':len(words(body)),'segments':segments_count})
    assert len(rows)>2253 and len(sources)==15
    with (work/'candidate.bin').open('wb') as f:
        for r in rows:write(f,r['id'],[vocab.setdefault(w,len(vocab)+1) for w in words(r['text'])])
    total=0
    with (work/'source.bin').open('wb') as f:
        for split in ('valid','train'):
            src=acquire(split,work);count=0;unique=set()
            for i,part in segments(src):
                if not part.strip():continue
                w=words(part.decode('utf-8'))
                if not w:continue
                if split=='train' and i==569570:continue
                h=hashlib.sha256(' '.join(w).encode()).digest()
                if h in unique:continue
                unique.add(h);write(f,total+1,[vocab.get(k,0) for k in w]);count+=1;total+=1
            assert count==({'valid':27630,'train':2717493}[split]),(split,count)
    assert total==2745123, total
    exe=work/'audit';subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror',str(ROOT/'foundation25/diverse31.cpp'),'-o',str(exe)],check=True)
    subprocess.run([str(exe),str(work/'candidate.bin'),str(work/'source.bin'),str(out/'rejected.txt')],check=True)
    bad={int(v) for v in (out/'rejected.txt').read_text().splitlines()}
    assert bad<={r['id'] for r in rows}
    good=[r for r in rows if r['id'] not in bad]
    for r in good:
        assert r['tokens_772']==len(a.encode(r['text']))+2 and r['tokens_1028']==len(b.encode(r['text']))+2
    (out/'candidate.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in good))
    report={'source_works':len(sources),'sources':sources,'candidate_segments':len(rows),'screened_segments':len(good),'rejected_segments':len(bad),'tokens_772':sum(r['tokens_772'] for r in good),'tokens_1028':sum(r['tokens_1028'] for r in good),'official_source_documents_scanned':total,'exact_passage_words':32,'near_duplicate_jaccard':.8,'shingle_words':5,'scope':'combined fifteen-edition candidate only; historical and broader evaluation quarantine still blocks admission; historical books may contain obsolete factual claims','both_tokenizers_exact_all_rows':True,'historical_admission':0,'training_admission':0}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F43_DIVERSE_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
