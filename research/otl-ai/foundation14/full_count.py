"""Stream all official training records with the immutable audited exclusion ledger.

Build exact dual-tokenizer counts after complete filtering. Optionally persist a
bounded *non-overlapping* extension shard set; full original file remains upstream.
"""
import argparse,functools,gzip,hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation12'));from prepare import acquire,segments,words,REVISION
sys.path.insert(0,str(ROOT/'foundation13'));from count_and_shard import tokenizer,counter
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('ledger',type=pathlib.Path);p.add_argument('work',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);p.add_argument('--extension-cutoff',type=int,default=400000);a=p.parse_args()
    assert 200000<a.extension_cutoff<=500000
    m=json.loads((a.ledger/'manifest.json').read_text());assert m['source_revision']==REVISION and m['persisted_corpus_violations']==[]
    for line in (a.ledger/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and digest(a.ledger/n)==h
    excluded={int(l) for l in (a.ledger/'excluded-raw-ids.txt').read_text().splitlines()}
    assert len(excluded)==m['total_explicit_ledger_ids'] and {569570,1922232}<=excluded
    a.work.mkdir(parents=True,exist_ok=False);a.out.mkdir(parents=True,exist_ok=False)
    src=acquire('train',a.work)
    t0,t1=tokenizer();c0,c1=counter(t0),counter(t1)
    seen=set();found=set();totals=[0,0];old_prefix=[0,0];prefix_docs=0;docs=0;empty=0;dup=0;milestones={};shards=[]
    shard=None;raw=None;shard_docs=0;st=[0,0];extension_docs=0;extension_tokens=[0,0]
    def close():
        nonlocal shard,raw,shard_docs,st
        if shard is None:return
        shard.close();raw.close()
        f=a.out/f'extension-{len(shards):03d}.jsonl.gz'
        shards.append({'file':f.name,'bytes':f.stat().st_size,'sha256':digest(f),'documents':shard_docs,'tokens_772':st[0],'tokens_1028':st[1]})
        shard=None;raw=None;shard_docs=0;st=[0,0]
    for i,part in segments(src):
        if not part.strip():empty+=1;continue
        s=part.decode('utf-8');w=words(s)
        if not w:raise ValueError('unexpected normalized-empty source')
        h=hashlib.sha256(' '.join(w).encode()).digest()
        if i==569570:found.add(i);continue
        if h in seen:dup+=1;continue
        seen.add(h)
        if i in excluded:found.add(i);continue
        s='\n'.join(l.strip() for l in s.splitlines() if l.strip())
        n0,n1=c0(s),c1(s)
        if docs<32:
            assert n0==len(t0.encode(s))+2 and n1==len(t1.encode(s))+2
        docs+=1;totals[0]+=n0;totals[1]+=n1
        if i<=200000:prefix_docs+=1;old_prefix[0]+=n0;old_prefix[1]+=n1
        elif i<=a.extension_cutoff:
            if shard is None:
                raw=(a.out/f'extension-{len(shards):03d}.jsonl.gz').open('xb')
                shard=gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6)
            shard.write((json.dumps({'upstream_id':i,'text':s,'text_sha256':hashlib.sha256(s.encode()).hexdigest(),'tokens_772':n0,'tokens_1028':n1},ensure_ascii=False,separators=(',',':'))+'\n').encode())
            shard_docs+=1;st[0]+=n0;st[1]+=n1;extension_docs+=1;extension_tokens[0]+=n0;extension_tokens[1]+=n1
            if st[0]>=10_000_000:close()
        for j,v in enumerate((772,1028)):
            for target in (20_000_000,100_000_000,200_000_000,500_000_000,1_000_000_000):
                k=f'{v}:{target}'
                if totals[j]>=target and k not in milestones:milestones[k]={'tokens':totals[j],'documents':docs,'last_upstream_id':i}
        if docs%250000==0:print('COUNT_PROGRESS',docs,totals,flush=True)
    close()
    assert found==excluded,(len(found),len(excluded),sorted(excluded-found)[:20])
    assert empty==205 and dup==1 and docs==m['distinct_eligible_after_audit'],(empty,dup,docs)
    assert prefix_docs==199859 and old_prefix==[108732630,102777676]
    assert sum(x['documents'] for x in shards)==extension_docs
    report={'source_revision':REVISION,'scope':'independent official TinyStories only; no historical admission','documents':docs,'tokens_772':totals[0],'tokens_1028':totals[1],'milestones':milestones,'excluded_raw_ids':len(excluded),'exact_duplicate_rows':dup,'empty_rows':empty,'prefix_reconciled':prefix_docs,'extension_first_raw_id':200001,'extension_last_raw_id':a.extension_cutoff,'extension_documents':extension_docs,'extension_tokens_772':extension_tokens[0],'extension_tokens_1028':extension_tokens[1],'shards':shards,'license':'CDLA-Sharing-1.0','historical_continuation_admitted_tokens':0}
    (a.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'ATTRIBUTION.txt').write_text('Source: roneneldan/TinyStories, official GPT4 V2 training file\nRevision: '+REVISION+'\nhttps://huggingface.co/datasets/roneneldan/TinyStories\nCDLA-Sharing-1.0: https://cdla.dev/sharing-1-0/\nModified: complete audited exclusion ledger, normalized formatting, provenance, exact token counts. Independent research only.\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('FULL_COUNT_RESULT',json.dumps({k:v for k,v in report.items() if k!='shards'}),flush=True)
if __name__=='__main__':main()
