"""Persist deterministic uniform samples across the *entire* qualified tail.
All normalization and exclusion checks precede sampling, so no prefix or duplicate overlap.
"""
import argparse,gzip,hashlib,json,pathlib,random,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation12'));from prepare import acquire,segments,words,REVISION
sys.path.insert(0,str(ROOT/'foundation13'));from count_and_shard import tokenizer,counter
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser()
    for n in ('ledger','existing','longtail','newtail','tail22','tail23','tail24','tail25','tail27','work','out'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args()
    for root in (a.ledger,a.existing,a.longtail,a.newtail,a.tail22,a.tail23,a.tail24,a.tail25,a.tail27):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and digest(root/n)==h
    existing={int(x) for x in (a.existing/'sample-ids.txt').read_text().splitlines()}
    longids={int(x) for x in (a.longtail/'sample-ids.txt').read_text().splitlines()}
    assert len(existing)==100000 and len(longids)==30867 and not existing&longids
    newids={int(x) for x in (a.newtail/'sample-ids.txt').read_text().splitlines()}
    assert len(newids)==100000 and not newids&(existing|longids)
    ids22={int(x) for x in (a.tail22/'sample-ids.txt').read_text().splitlines()}
    assert len(ids22)==150000 and not ids22&(existing|longids|newids)
    ids23={int(x) for x in (a.tail23/'sample-ids.txt').read_text().splitlines()}
    assert len(ids23)==150000 and not ids23&(existing|longids|newids|ids22)
    ids24={int(x) for x in (a.tail24/'sample-ids.txt').read_text().splitlines()}
    assert len(ids24)==200000 and not ids24&(existing|longids|newids|ids22|ids23)
    ids25={int(x) for x in (a.tail25/'sample-ids.txt').read_text().splitlines()}
    assert len(ids25)==250000 and not ids25&(existing|longids|newids|ids22|ids23|ids24)
    occupied=existing|longids|newids|ids22|ids23|ids24|ids25
    ids27={int(x) for x in (a.tail27/'sample-ids.txt').read_text().splitlines()}
    assert len(ids27)==550000 and not ids27&occupied
    occupied|=ids27;observed=set()
    meta=json.loads((a.ledger/'manifest.json').read_text());assert meta['source_revision']==REVISION
    excluded={int(l) for l in (a.ledger/'excluded-raw-ids.txt').read_text().splitlines()}
    assert len(excluded)==1980 and {569570,1922232}<=excluded
    a.work.mkdir(parents=True,exist_ok=False);a.out.mkdir(parents=True,exist_ok=False)
    src=acquire('train',a.work);t0,t1=tokenizer();c0,c1=counter(t0),counter(t1)
    assert not occupied&excluded and min(occupied)>400000
    tail_expected=2715514-1930571;sample_size=tail_expected;seed=290042
    selected=range(tail_expected)  # Persist every remaining eligible record.
    seen=set();found=set();docs=empty=dup=prefix=tail=sample=0;tot=[0,0];st=[0,0];shards=[];shard=None;raw=None;nsh=0;ids=[]
    def close():
        nonlocal shard,raw,nsh,st
        if shard is None:return
        shard.close();raw.close();f=a.out/f'tail-{len(shards):03d}.jsonl.gz'
        shards.append({'file':f.name,'sha256':digest(f),'bytes':f.stat().st_size,'documents':nsh,'tokens_772':st[0],'tokens_1028':st[1]})
        shard=raw=None;nsh=0;st=[0,0]
    for i,part in segments(src):
        if not part.strip():empty+=1;continue
        text=part.decode('utf-8');w=words(text);assert w
        h=hashlib.sha256(' '.join(w).encode()).digest()
        if i==569570:found.add(i);continue
        if h in seen:dup+=1;continue
        seen.add(h)
        if i in excluded:found.add(i);continue
        docs+=1
        if i<=400000:prefix+=1;continue
        if i in occupied:observed.add(i);continue
        rank=tail;tail+=1
        if rank not in selected:continue
        text='\n'.join(l.strip() for l in text.splitlines() if l.strip())
        n0,n1=c0(text),c1(text)
        if sample<32:assert n0==len(t0.encode(text))+2 and n1==len(t1.encode(text))+2
        if shard is None:
            raw=(a.out/f'tail-{len(shards):03d}.jsonl.gz').open('xb')
            shard=gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6)
        row={'upstream_id':i,'eligible_tail_rank':rank,'text':text,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'tokens_772':n0,'tokens_1028':n1}
        shard.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())
        nsh+=1;sample+=1;ids.append(i);st[0]+=n0;st[1]+=n1;tot[0]+=n0;tot[1]+=n1
        if st[0]>=10000000:close()
    close()
    assert observed==occupied and found==excluded and (docs,empty,dup,prefix,tail,sample)==(2715514,205,1,399704,tail_expected,sample_size)
    assert len(ids)==len(set(ids)) and not set(ids)&(excluded|occupied) and min(ids)>400000
    (a.out/'sample-ids.txt').write_text(''.join(f'{i}\n' for i in ids))
    report={'scope':'independent official TinyStories research; complete remaining disjoint tail, not historical admission','source_revision':REVISION,'full_documents_reconciled':docs,'existing_prefix_documents':prefix,'existing_total_documents':1930571,'eligible_tail_documents':tail,'sample_seed':seed,'documents':sample,'tokens_772':tot[0],'tokens_1028':tot[1],'combined_persisted_documents':1930571+sample,'combined_persisted_tokens_1028':1004377884+tot[1],'combined_persisted_tokens_772':1062365493+tot[0],'min_raw_id':min(ids),'max_raw_id':max(ids),'excluded_ids':len(excluded),'shards':shards,'license':'CDLA-Sharing-1.0','historical_continuation_admitted_tokens':0}
    (a.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'ATTRIBUTION.txt').write_text('Source: roneneldan/TinyStories, official GPT4 V2 training file\nRevision: '+REVISION+'\nhttps://huggingface.co/datasets/roneneldan/TinyStories\nCDLA-Sharing-1.0: https://cdla.dev/sharing-1-0/\nModified: complete audited exclusion ledger, all previously unpersisted eligible tail ranks, normalized formatting and exact token counts.\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F29_CORPUS_RESULT',json.dumps({k:v for k,v in report.items() if k!='shards'}),flush=True)
if __name__=='__main__':main()
