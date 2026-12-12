"""Read-only, independent eleven-part corpus reconciliation; no tensor allocation."""
import gzip,hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation12'))
from prepare import REVISION,words
sys.path.insert(0,str(ROOT/'foundation13'))
from count_and_shard import tokenizer,counter
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(root,extra,out):
    roots=[root/'foundation13/corpus-output',root/'foundation14/corpus-output',root/'foundation16/tail-output',root/'foundation19/long-tail-output',root/'foundation21/corpus-output',root/'foundation22/corpus-output',root/'foundation23/corpus-output',root/'foundation24/corpus-output',root/'foundation25/corpus-output',root/'foundation27/corpus-output',extra]
    ledger=root/'foundation14/ledger-output'
    for r in [ledger]+roots[1:]:
        seen=set()
        for line in (r/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1)
            assert pathlib.Path(n).name==n and n not in seen and digest(r/n)==h
            seen.add(n)
        assert seen
    rejects={int(i) for i in (ledger/'excluded-raw-ids.txt').read_text().splitlines()}
    assert len(rejects)==1980 and {569570,1922232}<=rejects
    a,b=tokenizer();c0,c1=counter(a),counter(b)
    ids=set();hashes=set();normalized=set();parts=[]
    expected=[199859,199845,100000,30867,100000,150000,150000,200000,250000,550000,784943]
    for index,(r,want) in enumerate(zip(roots,expected)):
        m=json.loads((r/'manifest.json').read_text())
        assert m['source_revision']==REVISION and m['historical_continuation_admitted_tokens']==0
        assert len({s['file'] for s in m['shards']})==len(m['shards'])
        total=[0,0,0];last=-1
        for sh in m['shards']:
            n=sh['file'];assert pathlib.Path(n).name==n
            p=r/n;assert p.stat().st_size==sh['bytes'] and digest(p)==sh['sha256']
            sums=[0,0,0]
            with gzip.open(p,'rt',encoding='utf-8') as f:
                for line in f:
                    row=json.loads(line);i=row['upstream_id'];s=row['text']
                    h=hashlib.sha256(s.encode()).digest()
                    norm=hashlib.sha256(' '.join(words(s)).encode()).digest()
                    assert last<i and i not in rejects and i not in ids
                    assert h.hex()==row['text_sha256'] and h not in hashes and norm not in normalized
                    last=i;ids.add(i);hashes.add(h);normalized.add(norm)
                    t0,t1=c0(s),c1(s)
                    assert (t0,t1)==(row['tokens_772'],row['tokens_1028'])
                    if sums[0]<4:
                        assert t0==len(a.encode(s))+2 and t1==len(b.encode(s))+2
                    sums[0]+=1;sums[1]+=t0;sums[2]+=t1
            assert sums==[sh['documents'],sh['tokens_772'],sh['tokens_1028']]
            total=[x+y for x,y in zip(total,sums)]
        keys=('extension_documents','extension_tokens_772','extension_tokens_1028') if index==1 else ('documents','tokens_772','tokens_1028')
        assert total==[m[k] for k in keys] and total[0]==want
        parts.append(dict(zip(('documents','tokens_772','tokens_1028'),total)))
        print('F29_RECONCILED',index+1,json.dumps(parts[-1]),flush=True)
    prior=[sum(p[k] for p in parts[:10]) for k in ('documents','tokens_772','tokens_1028')]
    assert prior==[1930571,1062365493,1004377884]
    full={k:sum(p[k] for p in parts) for k in parts[0]}
    assert full['documents']==len(ids)==len(hashes)==len(normalized)==2715514
    assert not ids&rejects
    report={**full,'parts':parts,'excluded_ids':len(rejects),'historical_admission':0,'unique_normalized_hashes':len(normalized),'unique_text_hashes':len(hashes),'both_tokenizers_recomputed':True,'full_shard_hashes_verified':True,'source_revision':REVISION}
    out.write_text(json.dumps(report,indent=2)+'\n')
    print('F29_FULL_CORPUS',json.dumps(report),flush=True)
if __name__=='__main__':
    verify(*map(pathlib.Path,sys.argv[1:]))
