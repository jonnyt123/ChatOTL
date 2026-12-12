"""Recover exact full exclusion ledger and independently reconcile persisted training prefix."""
import argparse,hashlib,json,pathlib,gzip
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('cross',type=pathlib.Path);p.add_argument('corpus',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
    assert digest(a.cross)=='9445902a111eedb99d1c4e5057570691ae051e471a5ef9d964f5be0efe1fa533'
    rows=[tuple(map(int,l.split())) for l in a.cross.read_text().splitlines()]
    assert len(rows)==1978 and len({r[0] for r in rows})==1978
    assert sum(r[1]>0 for r in rows)==1975 and sum(r[1] for r in rows)==2191 and sum(r[2] for r in rows)==0
    within=b'1626660\t1922232\n';assert hashlib.sha256(within).hexdigest()=='3dd839f0ca4eebee8261047ea430b6ae0822b9de9eaca50d5870ad99252a1e65'
    reject={r[0] for r in rows}|{1922232,569570}
    manifest=json.loads((a.corpus/'manifest.json').read_text());n=0;bad=[];last=-1
    for sh in manifest['shards']:
        path=a.corpus/sh['file'];assert digest(path)==sh['sha256']
        with gzip.open(path,'rt',encoding='utf-8') as f:
            for l in f:
                r=json.loads(l);i=r['upstream_id'];assert i>last;last=i;n+=1
                if i in reject:bad.append(i)
    assert n==199859 and not bad,bad
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'cross-rejected.tsv').write_bytes(a.cross.read_bytes())
    (a.out/'within-matches.tsv').write_bytes(within)
    (a.out/'excluded-raw-ids.txt').write_text(''.join(f'{i}\n' for i in sorted(reject)))
    report={'source_revision':'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64','original_audit_run':48910656339,'cross_rejected':1978,'passage_rejected':1975,'too_short_shingle_rejected':3,'within_duplicate_pair':[1626660,1922232],'within_duplicate_remove':1922232,'explicit_exclusion':569570,'total_explicit_ledger_ids':len(reject),'distinct_eligible_after_audit':2717493-1978-1,'normalized_exact_duplicate_and_empty_handling':'apply prepare.py first; 569570 already removed in 2717493 count','persisted_corpus_documents_reconciled':n,'persisted_corpus_violations':bad,'historical_continuation_admitted_tokens':0,'scope':'independent TinyStories research only; historical Foundation02 absent'}
    (a.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('LEDGER_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
