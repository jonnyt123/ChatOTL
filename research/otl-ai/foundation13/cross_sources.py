"""Normalize the 44 pinned book bodies, exact official validation and persisted candidate shards."""
import argparse,gzip,hashlib,json,pathlib,struct,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation04'));from audit import book_body,git_blob_sha
sys.path.insert(0,str(ROOT/'foundation12'));from prepare import acquire,segments,words
from book_repair import extract
def main():
    p=argparse.ArgumentParser();p.add_argument('corpus',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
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
    m=json.loads((a.corpus/'manifest.json').read_text())
    assert m['documents']==199859
    n=0
    with (a.out/'train.bin').open('xb') as f:
        for sh in m['shards']:
            path=a.corpus/sh['file']
            with path.open('rb') as raw:assert hashlib.file_digest(raw,'sha256').hexdigest()==sh['sha256']
            with gzip.open(path,'rt',encoding='utf-8') as g:
                for line in g:
                    r=json.loads(line);s=r['text'];assert hashlib.sha256(s.encode()).hexdigest()==r['text_sha256']
                    assert r['upstream_id']!=569570;write(f,r['upstream_id'],s);n+=1
    assert n==199859
    v=0
    with (a.out/'valid.bin').open('xb') as f:
        for i,part in segments(acquire('valid',a.out)):
            if not part.strip():continue
            write(f,i,part.decode('utf-8'));v+=1
    assert v==27630
    print('CROSS_SOURCE_PREPARED',json.dumps({'books':books,'training_documents':n,'validation_documents':v,'historical_corpus_available':False}),flush=True)
if __name__=='__main__':main()
