"""Normalize 44 pinned book bodies and full post-ledger official training population."""
import argparse,gzip,hashlib,json,pathlib,struct,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation04'));from audit import book_body,git_blob_sha
sys.path.insert(0,str(ROOT/'foundation12'));from prepare import acquire,segments,words
from book_repair import extract
def main():
    p=argparse.ArgumentParser();p.add_argument('ledger',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);vocab={}
    def write(f,i,s):
        w=words(s);ids=[vocab.setdefault(x,len(vocab)+1) for x in w]
        assert ids;f.write(struct.pack('<II',i,len(ids)));f.write(struct.pack(f'<{len(ids)}I',*ids));return len(ids)
    books=[]
    with (a.out/'books.bin').open('xb') as f:
        for phase in range(4,9):
            for r in json.loads((ROOT/f'foundation{phase:02d}/acquisition-manifest.json').read_text())['records']:
                i=r['id'];raw=pathlib.Path(r['stored_path']).read_bytes();assert git_blob_sha(raw)==r['stored_blob']
                s=extract(i,raw)[0] if i in (16487,20522) else book_body(raw)
                books.append({'id':i,'words':write(f,i,s),'body_sha256':hashlib.sha256(s.encode()).hexdigest()})
    assert len(books)==44
    for line in (a.ledger/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1);assert pathlib.Path(name).name==name
        with (a.ledger/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
    excluded={int(x) for x in (a.ledger/'excluded-raw-ids.txt').read_text().splitlines()}
    assert len(excluded)==1980 and {569570,1922232}<=excluded
    v=0;valid=set()
    with (a.out/'valid.bin').open('xb') as f:
        for i,part in segments(acquire('valid',a.out)):
            if not part.strip():continue
            s=part.decode('utf-8');h=hashlib.sha256(' '.join(words(s)).encode()).digest()
            assert h not in valid;valid.add(h);write(f,i,s);v+=1
    assert v==27630
    n=empty=dup=0;seen=set();found=set()
    with (a.out/'train.bin').open('xb') as f:
        for i,part in segments(acquire('train',a.out)):
            if not part.strip():empty+=1;continue
            s=part.decode('utf-8');w=words(s);assert w
            h=hashlib.sha256(' '.join(w).encode()).digest()
            if i==569570:found.add(i);continue
            assert h not in valid
            if h in seen:dup+=1;continue
            seen.add(h)
            if i in excluded:found.add(i);continue
            ids=[vocab.setdefault(x,len(vocab)+1) for x in w]
            f.write(struct.pack('<II',i,len(ids)));f.write(struct.pack(f'<{len(ids)}I',*ids));n+=1
            if n%500000==0:print('BOOK_CROSS_PROGRESS',n,flush=True)
    assert found==excluded and (n,empty,dup)==(2715514,205,1)
    (a.out/'source-manifest.json').write_text(json.dumps({'books':books,'training_documents':n,'validation_documents':v,'excluded_ids':len(excluded),'historical_corpus_available':False},indent=2)+'\n')
    print('CROSS_SOURCE_PREPARED',json.dumps({'books':books,'training_documents':n,'validation_documents':v,'historical_corpus_available':False}),flush=True)
if __name__=='__main__':main()
