"""Reconcile retained public-domain source and compare with accessible research evaluation records.
Does not certify unrecovered Foundation02 or absent historical source material.
"""
import hashlib,json,pathlib,re,struct,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation12'))
from prepare import words
sys.path.insert(0,str(ROOT/'foundation13'))
from count_and_shard import tokenizer,counter
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(root):
    names=set()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and n not in names and digest(root/n)==h
        names.add(n)
    return names
def write(f,i,ids):
    f.write(struct.pack('<II',i,len(ids)));f.write(struct.pack(f'<{len(ids)}I',*ids))
def cases(v):
    if isinstance(v,list):
        for a in v:yield from cases(a)
    elif isinstance(v,dict):
        if isinstance(v.get('prompt'),str):
            yield v['prompt']+'\n'+str(v.get('answer',''))
        elif isinstance(v.get('text'),str):yield v['text']
        else:
            for a in v.values():yield from cases(a)
def main():
    root,work,out=map(pathlib.Path,sys.argv[1:]);work.mkdir(parents=True,exist_ok=False);out.mkdir(parents=True,exist_ok=False)
    src=root/'foundation43/diverse-output';verify(src)
    manifest=json.loads((src/'manifest.json').read_text())
    assert manifest['source_works']==15 and manifest['training_admission']==manifest['historical_admission']==0
    for s in manifest['sources']:
        assert digest(src/f"pg{s['id']}.txt")==s['source_sha256']
        assert digest(src/f"pg{s['id']}-metadata.html")==s['metadata_sha256']
    rows=[json.loads(l) for l in (src/'candidate.jsonl').open(encoding='utf-8')]
    assert len(rows)==2729
    a,b=tokenizer();c0,c1=counter(a),counter(b);seen=set();vocab={}
    with (work/'candidate.bin').open('wb') as f:
        for r in rows:
            text=r['text'];w=words(text);h=hashlib.sha256(' '.join(w).encode()).hexdigest()
            assert h==r['normalized_sha256'] and h not in seen and hashlib.sha256(text.encode()).hexdigest()==r['text_sha256']
            seen.add(h)
            assert c0(text)==len(a.encode(text))+2==r['tokens_772']
            assert c1(text)==len(b.encode(text))+2==r['tokens_1028']
            write(f,r['id'],[vocab.setdefault(k,len(vocab)+1) for k in w])
    assert sum(r['tokens_772'] for r in rows)==2937721 and sum(r['tokens_1028'] for r in rows)==2769504
    counts={};n=0;eval_seen=set()
    paths=('foundation22/response-output','foundation24/byte-output','foundation29/paired-output','foundation29/human-output','foundation30/grounded-output','foundation30/quality-output','foundation32/grounded-output','foundation33/grounded-output','foundation33/human-output','foundation33/quality-output','foundation34/byte-output','foundation35/quality-output','foundation38/grounded-output','foundation39/span-output','foundation39/quality-output','foundation39/human-output','foundation41/span-output','foundation42/wide-output','foundation42/scale-output')
    with (work/'comparison.bin').open('wb') as f:
        def scan(key,records):
            nonlocal n
            count=0
            for s in records:
                w=words(s)
                if not w:continue
                h=hashlib.sha256(' '.join(w).encode()).digest()
                if h in eval_seen:continue
                eval_seen.add(h);n+=1;count+=1
                write(f,n,[vocab.get(k,0) for k in w])
            counts[key]=count
        for p in paths:
            d=root/p;verify(d)
            data=json.loads((d/'benchmark.json').read_text())
            # Cases in retained reports include baseline and final; normalize and deduplicate.
            scan(p+'/benchmark.json',cases(data))
            for name in ('human-test.jsonl','valid-qualified.jsonl','test.jsonl','remaining-official.jsonl'):
                file=d/name
                if file.exists():scan(p+'/'+name,(s for l in file.open(encoding='utf-8') for s in cases(json.loads(l))))
        # Enumerate actually present raw editions, not names inferred from past reports.
        historical=[]
        for file in sorted(ROOT.rglob('*.txt')):
            if not file.is_file() or file.stat().st_size>15000000:continue
            if 'output' not in str(file.parent):continue
            try:text=file.read_text(encoding='utf-8-sig')
            except UnicodeError:continue
            if not re.search(r'(?im)^\*\*\* START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK',text):continue
            if digest(file) in {s['source_sha256'] for s in manifest['sources']}:continue
            key=str(file.relative_to(ROOT))
            historical.append({'path':key,'sha256':digest(file)})
            # Full book retains every contiguous 32-word passage.
            scan('historical/'+key,[text])
    assert n>=100
    cpp=(ROOT/'foundation25/diverse31.cpp').read_text()
    cpp=cpp.replace('../foundation13/audit.cpp',str(ROOT/'foundation13/audit.cpp')).replace('if(n!=2745123)',f'if(n!={n})')
    source=work/'audit.cpp';source.write_text(cpp)
    exe=work/'audit';subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror',str(source),'-o',str(exe)],check=True)
    subprocess.run([str(exe),str(work/'candidate.bin'),str(work/'comparison.bin'),str(out/'rejected.txt')],check=True)
    bad={int(x) for x in (out/'rejected.txt').read_text().splitlines()}
    assert bad<={r['id'] for r in rows}
    good=[r for r in rows if r['id'] not in bad]
    (out/'candidate.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in good))
    report={'candidate_source_manifest_sha256':digest(src/'manifest.json'),'verified_segments':len(rows),'surviving_segments':len(good),'tokens_1028':sum(r['tokens_1028'] for r in good),'tokens_772':sum(r['tokens_772'] for r in good),'both_tokenizers_exact_all_rows':True,'comparison_records':n,'comparison_counts':counts,'available_historical_raw_editions':historical,'historical_clearance_complete':False,'training_admission':0,'historical_admission':0,'scope':'retained evaluation material and actually present raw editions only; no claim of complete historical clearance'}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F45_CORPUS_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
