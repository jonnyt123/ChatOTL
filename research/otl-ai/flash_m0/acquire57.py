"""Acquire pinned public OASST1 source for mechanical screening only.
No raw conversation text, user IDs, or model weights are published.
"""
import argparse,json,pathlib,urllib.request,hashlib,collections,sys
from data_gate import validate_manifest,sha,norm
from full_gate53 import audit
from count53 import account
from account54 import account54
from private57 import packet
REV='fdf72ae0827c1cda404aff25b6603abec9e3399b'
BASE='https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/'+REV+'/'
FILES={'LICENSE':'LICENSE','README.md':'README.md','train.parquet':'data/train-00000-of-00001-b42a775f407cee45.parquet','validation.parquet':'data/validation-00000-of-00001-134b8fd0c89408b6.parquet'}
def fetch(url,p,cap):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'ChatOTL research candidate audit'}),timeout=90) as r,p.open('wb') as f:
        n=0
        while b:=r.read(1024*1024):
            n+=len(b)
            if n>cap:raise ValueError('download cap')
            f.write(b)
def verify(d):
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        if pathlib.Path(n).name!=n or sha(d/n)!=h:raise ValueError('blocked source integrity')
def blocked_text(root):
    panel=root/'foundation49/panel-output';inputs=root/'foundation50/inputs-output';diag=root/'foundation50/diagnostic-output';res=root/'foundation35/quality-output'
    quarantine=root/'foundation43/diverse-output';rehearsal=root/'foundation48/nano-rehearsal-output'
    for d in (panel,inputs,diag,res,quarantine,rehearsal):verify(d)
    for d,n in ((panel,'candidate-panel.jsonl'),(res,'remaining-official.jsonl'),(quarantine,'candidate.jsonl')):
        for l in (d/n).open():yield json.loads(l)['text']
    for r in json.loads((inputs/'generation-candidates.json').read_text()):yield r['prompt']
    for d in (diag,rehearsal):
        for r in json.loads((d/'blind-review.json').read_text()):
            yield r['prompt']
            for o in r['outputs']:yield o['completion'];yield r['prompt']+'\n'+o['completion']
    from eval_candidates52 import candidates
    for r in candidates():yield r['prompt']
def main(root,work,out):
    import pyarrow.parquet as pq
    work.mkdir(parents=True,exist_ok=False);out.mkdir(parents=True,exist_ok=False)
    fetch('https://huggingface.co/api/datasets/OpenAssistant/oasst1/revision/'+REV,work/'metadata.json',2_000_000)
    for n,p in FILES.items():fetch(BASE+p,work/n,60_000_000)
    m={'schema':'flash-candidate-v1','source':'OpenAssistant/oasst1','revision':REV,'license':'Apache-2.0','status':'quarantine','training_admission':0,'final_evaluation_admission':0,'files':{p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in work.iterdir()}}
    validate_manifest(work,m)
    # Reconcile exact source bytes against the first verified acquisition.
    expected={'train.parquet':'bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e','validation.parquet':'24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416','LICENSE':'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4','README.md':'68483ac2fcc2f3f7779f453352363827678070ef35b6d746ccb2ca6958540fff'}
    assert all(m['files'][k]['sha256']==v for k,v in expected.items())
    counts={};rows=[];all_groups={}
    for split in ('train','validation'):
        table=pq.read_table(work/(split+'.parquet'),columns=['message_id','parent_id','message_tree_id','text','role','lang','deleted','synthetic','review_result'])
        raw=table.to_pylist();by={r['message_id']:r for r in raw}
        if len(by)!=len(raw):raise ValueError('duplicate upstream IDs')
        for r in raw:
            g=r['message_tree_id']
            if all_groups.setdefault(g,split)!=split:raise ValueError('upstream tree overlap')
        candidates=[]
        for r in raw:
            p=by.get(r['parent_id'])
            if not p or r['role']!='assistant' or p['role']!='prompter':continue
            if any(x['lang']!='en' or x['deleted'] is not False or x['synthetic'] is not False or x['review_result'] is not True for x in (p,r)):continue
            if p['message_tree_id']!=r['message_tree_id']:raise ValueError('tree mismatch')
            if not all(isinstance(x['text'],str) and norm(x['text']) and len(x['text'].encode())<=2048 for x in (p,r)):continue
            candidates.append({'id':r['message_id'],'group':r['message_tree_id'],'source':m['source'],'split':split,'prompt':p['text'],'answer':r['text']})
        candidates.sort(key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
        take=candidates;rows.extend(take)
        counts[split]={'source_messages':len(raw),'eligible_candidate_pairs':len(candidates),'screened_pairs':len(take)}
    if min(counts[s]['screened_pairs'] for s in counts)==0:raise ValueError('empty source candidates')
    assert len(rows)==22647 and counts['train']['screened_pairs']==21550 and counts['validation']['screened_pairs']==1097
    blocked=list(blocked_text(root))
    # Explicitly recover the retained extraction comparison records too.
    route=root/'foundation47/route-output';verify(route)
    def cases(v):
        if isinstance(v,list):
            for x in v:yield from cases(x)
        elif isinstance(v,dict):
            if isinstance(v.get('prompt'),str):
                yield v['prompt']+'\n'+str(v.get('answer',''))
            elif isinstance(v.get('text'),str):yield v['text']
            else:
                for x in v.values():yield from cases(x)
    extra=list(cases(json.loads((route/'benchmark.json').read_text())))
    assert len(extra)>0
    blocked.extend(extra)
    survivors,report=audit(rows,blocked)
    final_rows,final=audit(survivors,blocked)
    assert len(final_rows)==len(survivors)
    assert final['cross_split_pairs']==final['blocked_matches']==final['within_split_exact_duplicate_records']==final['within_split_near_duplicate_records']==final['lexical_flagged_records']==0
    report.update({'scope':'full eligible pool mechanical screen; not privacy/content review or historical clearance; raw text discarded','source_counts':counts,'source_tree_count':len(all_groups),'source_manifest':m,'extra_extraction_records':len(extra),'survivor_reaudit':final,'accounting':account(survivors,root),'training_admission':0,'final_evaluation_admission':0})
    assert len(survivors)==15773 and report['survivor_ids_sha256']=='19afeae01159c340829d96c746aa2f68800e933d6c36c7bb61c1ae16ab5edec0'
    original=root/'foundation53/full-output';verify(original)
    expected=json.loads((original/'candidate-audit.json').read_text());assert report['accounting']==expected['accounting']
    lengths=account54(survivors,root)
    (out/'length-accounting.json').write_text(json.dumps(lengths,indent=2)+'\n')
    private=work/'private-review';review=packet(survivors,m,private)
    (out/'review-commitment.json').write_text(json.dumps(review,indent=2)+'\n')
    print('FLASH57_PRIVATE',json.dumps(review),flush=True)
    print('FLASH54_ACCOUNT',json.dumps({'screen':lengths['screen'],'vocab':lengths['hierarchical_manifest']['vocab'],'distributions':{scope:{split:{k:{a:b for a,b in v.items() if a!='exact_histogram'} for k,v in d['tokenizers'].items()} for split,d in ds.items()} for scope,ds in lengths['distributions'].items()},'prospective_budget':lengths['prospective_budget']}),flush=True)
    # Only aggregate counts and manifests; no raw conversation text or user IDs.
    for name,value in [('candidate-audit.json',report),('source-manifest.json',m)]:
        (out/name).write_text(json.dumps(value,indent=2)+'\n')
    for n in ('LICENSE','README.md'):
        (out/('upstream-'+n)).write_bytes((work/n).read_bytes())
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir())))
    print('FLASH54_RECONCILE',json.dumps({k:v for k,v in report.items() if k not in ('source_manifest','survivor_reaudit')}),flush=True)
if __name__=='__main__':main(*map(pathlib.Path,sys.argv[1:]))
