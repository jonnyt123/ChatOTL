"""Immutable nine-part corpus loader with complete exclusion ledger."""
import array,functools,gzip,hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation13'));import resume_control as rc
tc=rc.tc
def load(prefix,extension,ledger,tok,tail,longtail,newtail,tail22,tail23,tail24,tail25):
    prefix,extension,ledger,tail,longtail,newtail,tail22,tail23,tail24,tail25=map(pathlib.Path,(prefix,extension,ledger,tail,longtail,newtail,tail22,tail23,tail24,tail25))
    # The original prefix predates top-level SHA256SUMS; its pinned
    # manifest and every individual shard hash remain mandatory below.
    for root in (extension,ledger,tail,longtail,newtail,tail22,tail23,tail24,tail25):
        for line in (root/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    rejects={int(s) for s in (ledger/'excluded-raw-ids.txt').read_text().splitlines()}
    assert len(rejects)==1980 and {569570,1922232}<=rejects
    @functools.lru_cache(maxsize=262144)
    def piece(s):return tuple(tok.encode(s))
    docs=[];seen=set();total=0;oldtotal=0;counts=[]
    for root,expected in ((prefix,199859),(extension,199845),(tail,100000),(longtail,30867),(newtail,100000),(tail22,150000),(tail23,150000),(tail24,200000),(tail25,250000)):
        m=json.loads((root/'manifest.json').read_text());assert m['historical_continuation_admitted_tokens']==0
        last=-1
        before=len(docs);start=total;start_old=oldtotal
        for sh in m['shards']:
            path=root/sh['file'];assert rc.digest(path)==sh['sha256'];n=t=o=0
            with gzip.open(path,'rt',encoding='utf-8') as f:
                for line in f:
                    r=json.loads(line);i=r['upstream_id'];s=r['text']
                    assert last<i and i not in rejects and i not in seen;last=i;seen.add(i)
                    if root==longtail:assert i>400000 and r['tokens_1028']>1024
                    assert hashlib.sha256(s.encode()).hexdigest()==r['text_sha256']
                    ids=array.array('H',[tc.BOS]);ids.extend(j for p in tok.pieces(s) for j in piece(p));ids.append(tc.EOS)
                    assert len(ids)==r['tokens_1028']
                    if n<4:assert list(ids)==[tc.BOS]+tok.encode(s)+[tc.EOS]
                    docs.append(ids);n+=1;t+=len(ids);o+=r['tokens_772']
            assert (n,t,o)==(sh['documents'],sh['tokens_1028'],sh['tokens_772'])
            total+=t;oldtotal+=o
        assert len(docs)-before==expected
        counts.append({'documents':expected,'tokens_1028':total-start,'tokens_772':oldtotal-start_old})
        print('CORPUS_RECONCILED',json.dumps(counts[-1]),flush=True)
    assert len(docs)==len(seen)==1380571 and total==729194672 and oldtotal==771155914
    assert sum(len(s)>1536 for s in docs)==19450 and sum(len(s)>2048 for s in docs)==3549
    return docs,{'documents':len(docs),'tokens_1028':total,'tokens_772':oldtotal,'parts':counts,'excluded_ids':len(rejects)}
