"""Private, deterministic reviewer index over exactly reconciled candidates.
No text or identifiers in public summary. Reviewers locate text locally in pinned source.
"""
import collections,hashlib,json,os,pathlib
from review53 import canonical
from account54 import extra_screen
from ledger54 import require
EXPECTED='352f2db34953684e15182f4d493b4d8748fdc892751a0f21b2353063587d0891'
def digest(x):return hashlib.sha256(x).hexdigest()
def packet(rows,source,private):
    kept,screen=extra_screen(rows)
    require(screen['survivor_ids_sha256']==EXPECTED and len(kept)==15698,'survivor commitment mismatch')
    require(collections.Counter(r['split'] for r in kept)=={'train':14938,'validation':760},'split mismatch')
    private=pathlib.Path(private);private.mkdir(mode=0o700,exist_ok=False)
    require(private.stat().st_mode&0o777==0o700,'private directory mode')
    records=[]
    for r in sorted(kept,key=lambda r:r['id']):
        records.append(dict(id=r['id'],source=r['source'],tree=r['group'],split=r['split'],
            prompt_sha256=digest(r['prompt'].encode()),answer_sha256=digest(r['answer'].encode()),
            prompt_bytes=len(r['prompt'].encode()),answer_bytes=len(r['answer'].encode()),decision=None,reason=None))
    require(len({r['id'] for r in records})==len(records),'duplicate index')
    payload=dict(schema='flash-private-source-review-v1',source_manifest=source,survivor_ids_sha256=EXPECTED,items=records,
        review_requirements=['Verify source rights for intended use and distribution','Inspect each prompt and answer locally for privacy, unsafe content and suitability','Record independent decisions with reasons and authenticated identity','Re-quarantine implicated trees and freeze new survivor commitment before any approval'])
    data=canonical(payload)
    fd=os.open(private/'index.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as f:f.write(data)
    require((private/'index.json').read_bytes()==data,'index reload mismatch')
    return dict(scope='private review index generated from exact source; no conversation text or IDs retained publicly',
        source_revision=source['revision'],source_manifest_sha256=digest(canonical(source)),survivor_ids_sha256=EXPECTED,
        private_index_sha256=digest(data),records=len(records),split_counts=dict(collections.Counter(r['split'] for r in records)),
        source_review_decisions=0,independent_identity_enrolled=False,training_admission=0,final_evaluation_admission=0)
