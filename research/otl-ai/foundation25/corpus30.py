"""Immutable eleven-part corpus loader with complete exclusion ledger."""
import array,functools,gzip,hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation13'));import resume_control as rc
from count_and_shard import tokenizer,counter
from prepare import REVISION
tc=rc.tc
def load(prefix,extension,ledger,tok,tail,longtail,newtail,tail22,tail23,tail24,tail25,tail27,tail29):
    prefix,extension,ledger,tail,longtail,newtail,tail22,tail23,tail24,tail25,tail27,tail29=map(pathlib.Path,(prefix,extension,ledger,tail,longtail,newtail,tail22,tail23,tail24,tail25,tail27,tail29))
    # The original prefix predates top-level SHA256SUMS; its pinned
    # manifest and every individual shard hash remain mandatory below.
    for root in (extension,ledger,tail,longtail,newtail,tail22,tail23,tail24,tail25,tail27,tail29):
        for line in (root/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    reconciled=json.loads((tail29/'reconciliation.json').read_text())
    assert reconciled['documents']==reconciled['unique_normalized_hashes']==reconciled['unique_text_hashes']==2715514
    assert reconciled['both_tokenizers_recomputed'] and reconciled['full_shard_hashes_verified'] and reconciled['historical_admission']==0
    rejects={int(s) for s in (ledger/'excluded-raw-ids.txt').read_text().splitlines()}
    assert len(rejects)==1980 and {569570,1922232}<=rejects
    @functools.lru_cache(maxsize=262144)
    def piece(s):return tuple(tok.encode(s))
    oldtok,newtok=tokenizer();oldcount=counter(oldtok)
    assert tok.size==newtok.size==1028
    docs=[];seen=set();text_hashes=set();total=0;oldtotal=0;counts=[]
    for root,expected in ((prefix,199859),(extension,199845),(tail,100000),(longtail,30867),(newtail,100000),(tail22,150000),(tail23,150000),(tail24,200000),(tail25,250000),(tail27,550000),(tail29,784943)):
        m=json.loads((root/'manifest.json').read_text());assert m['historical_continuation_admitted_tokens']==0 and m['source_revision']==REVISION
        assert len({sh['file'] for sh in m['shards']})==len(m['shards'])
        last=-1
        before=len(docs);start=total;start_old=oldtotal
        for sh in m['shards']:
            assert pathlib.Path(sh['file']).name==sh['file']
            path=root/sh['file'];assert path.stat().st_size==sh['bytes'] and rc.digest(path)==sh['sha256'];n=t=o=0
            with gzip.open(path,'rt',encoding='utf-8') as f:
                for line in f:
                    r=json.loads(line);i=r['upstream_id'];s=r['text']
                    assert last<i and i not in rejects and i not in seen;last=i;seen.add(i)
                    if root==longtail:assert i>400000 and r['tokens_1028']>1024
                    digest=hashlib.sha256(s.encode()).hexdigest();assert digest==r['text_sha256'] and digest not in text_hashes;text_hashes.add(digest)
                    ids=array.array('H',[tc.BOS]);ids.extend(j for p in tok.pieces(s) for j in piece(p));ids.append(tc.EOS)
                    assert len(ids)==r['tokens_1028']
                    original=oldcount(s);assert original==r['tokens_772']
                    if n<4:assert list(ids)==[tc.BOS]+tok.encode(s)+[tc.EOS]
                    docs.append(ids);n+=1;t+=len(ids);o+=original
            assert (n,t,o)==(sh['documents'],sh['tokens_1028'],sh['tokens_772'])
            total+=t;oldtotal+=o
        assert len(docs)-before==expected
        keys=('extension_documents','extension_tokens_1028','extension_tokens_772') if root==extension else ('documents','tokens_1028','tokens_772')
        assert (expected,total-start,oldtotal-start_old)==tuple(m[k] for k in keys)
        counts.append({'documents':expected,'tokens_1028':total-start,'tokens_772':oldtotal-start_old})
        print('CORPUS_RECONCILED',json.dumps(counts[-1]),flush=True)
    assert len(docs)==len(seen)==len(text_hashes)==2715514 and total==1396737385 and oldtotal==1477573898
    assert sum(len(s)>1536 for s in docs)>=19450 and sum(len(s)>2048 for s in docs)>=3549
    assert counts==[{k:p[k] for k in ('documents','tokens_1028','tokens_772')} for p in reconciled['parts']]
    return docs,{'documents':len(docs),'tokens_1028':total,'tokens_772':oldtotal,'parts':counts,'excluded_ids':len(rejects),'historical_admission':0,'original_counts_recomputed':True,'extended_counts_recomputed':True,'unique_text_hashes':len(text_hashes)}
