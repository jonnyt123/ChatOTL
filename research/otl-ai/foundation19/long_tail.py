"""Acquire disjoint naturally long TinyStories documents, never concatenate.
Complete official normalization and exclusion reconciliation; existing
399704 prefix and 100000 tail sample excluded from new persisted shards."""
import argparse,gzip,hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation12'));from prepare import acquire,segments,words,REVISION
sys.path.insert(0,str(ROOT/'foundation13'));from count_and_shard import tokenizer,counter
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(root):
    for l in (root/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and digest(root/n)==h
def main():
    p=argparse.ArgumentParser()
    for n in ('ledger','existing','work','out'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();check(a.ledger);check(a.existing)
    excluded={int(l) for l in (a.ledger/'excluded-raw-ids.txt').read_text().splitlines()}
    existing={int(l) for l in (a.existing/'sample-ids.txt').read_text().splitlines()}
    assert len(excluded)==1980 and {569570,1922232}<=excluded and len(existing)==100000 and not existing&excluded
    assert min(existing)>400000
    a.work.mkdir(parents=True,exist_ok=False);a.out.mkdir(parents=True,exist_ok=False)
    src=acquire('train',a.work);t0,t1=tokenizer();c0,c1=counter(t0),counter(t1)
    seen=set();found=set();old=set();docs=empty=dup=prefix=0;count=0;tot=[0,0];short_selected=0
    limits=(768,1024,1536,2048,3072,4096);census={str(k):0 for k in limits};new_census={str(k):0 for k in limits}
    shards=[];raw=None;gz=None;st=[0,0];nsh=0;ids=[];maximum=0
    def close():
        nonlocal raw,gz,st,nsh
        if gz is None:return
        gz.close();raw.close();f=a.out/f'long-{len(shards):03d}.jsonl.gz'
        shards.append({'file':f.name,'sha256':digest(f),'bytes':f.stat().st_size,'documents':nsh,'tokens_772':st[0],'tokens_1028':st[1]})
        raw=gz=None;st=[0,0];nsh=0
    for i,part in segments(src):
        if not part.strip():empty+=1;continue
        text=part.decode('utf-8');w=words(text);assert w
        h=hashlib.sha256(' '.join(w).encode()).digest()
        if i==569570:found.add(i);continue
        if h in seen:dup+=1;continue
        seen.add(h)
        if i in excluded:found.add(i);continue
        docs+=1
        if i<=400000:prefix+=1
        if i in existing:old.add(i)
        text='\n'.join(l.strip() for l in text.splitlines() if l.strip())
        # Every BPE token covers at least one UTF8 byte. Short bytes cannot
        # exceed the minimum context threshold after adding BOS/EOS.
        if len(text.encode())+2<=768:continue
        n1=c1(text);maximum=max(maximum,n1)
        for k in limits:census[str(k)]+=n1>k
        if i<=400000 or i in existing:continue
        for k in limits:new_census[str(k)]+=n1>k
        if n1<=1024:continue
        # Retain every >1536 document, plus bounded deterministic
        # upstream-order supplement of 15k documents >1024 and <=1536.
        if n1<=1536:
            if short_selected>=15000:continue
            short_selected+=1
        n0=c0(text)
        if count<32:assert n0==len(t0.encode(text))+2 and n1==len(t1.encode(text))+2
        if gz is None:
            raw=(a.out/f'long-{len(shards):03d}.jsonl.gz').open('xb')
            gz=gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6)
        row={'upstream_id':i,'text':text,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'tokens_772':n0,'tokens_1028':n1}
        gz.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())
        ids.append(i);count+=1;nsh+=1;st[0]+=n0;st[1]+=n1;tot[0]+=n0;tot[1]+=n1
        if st[0]>=10000000:close()
    close()
    assert found==excluded and old==existing and (docs,empty,dup,prefix)==(2715514,205,1,399704)
    assert len(ids)==len(set(ids)) and not set(ids)&(excluded|existing) and all(i>400000 for i in ids)
    assert count==new_census['1536']+min(15000,new_census['1024']-new_census['1536'])
    (a.out/'sample-ids.txt').write_text(''.join(f'{i}\n' for i in ids))
    report={'source_revision':REVISION,'source_sha256':digest(src),'full_documents_reconciled':docs,'full_length_census':census,'disjoint_length_census':new_census,'max_document_tokens':maximum,'existing_documents':499704,'documents':count,'tokens_772':tot[0],'tokens_1028':tot[1],'combined_documents':499704+count,'combined_tokens_1028':256879396+tot[1],'selection':'all remaining >1536-token documents; first up to 15000 remaining 1025..1536-token documents in upstream order; not a representative sample','excluded_ids':1980,'shards':shards,'license':'CDLA-Sharing-1.0','historical_continuation_admitted_tokens':0}
    (a.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'ATTRIBUTION.txt').write_text('Source: roneneldan/TinyStories GPT4 V2 training file\nRevision: '+REVISION+'\nhttps://huggingface.co/datasets/roneneldan/TinyStories\nCDLA-Sharing-1.0 https://cdla.dev/sharing-1-0/\nModified: audited exclusion ledger, disjoint length-based sample, normalized formatting and exact tokenizer counts.\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F19_LONG_TAIL_RESULT',json.dumps({k:v for k,v in report.items() if k!='shards'}),flush=True)
if __name__=='__main__':main()
