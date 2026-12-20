"""F98: immutable F97 fitting pool, fresh disjoint SNLI holdouts."""
from pathlib import Path
import json
import plan97 as prior
from plan97 import SEEDS,MODES,STEPS,REPLAY,POSITIONS,GENRES,CAP,clauses,groups,hash_rows,plan,pick,acquire,quarantine
from corpus86 import c,load,require
from panel89 import fresh
from panel94 import fresh_new

F97_MANIFEST='a954c1587bfc986e2ddfbe68c6ff6c34934697f4c1efa96015d721f9edb5003b'
F97_RESULTS='44a34b697473674b24af6d07ac57feed9eccf2babe8940d0c6d054ec0470e1cd'

def isolate(root,cache,natural,panels,held94,held95):
    _,aux,_,_=load(root,cache)
    extra=fresh(root,cache,natural[:20400],aux,panels)
    p94=fresh_new(root,cache,natural[:20400],aux,panels,extra)
    require(c.canonical([c.row_manifest(r) for r in p94])==Path(held94).read_bytes(),'F94 replay')
    p95=fresh_new(root,cache,natural[:20400],aux,panels,dict(extra,f94=p94))
    require(c.canonical([c.row_manifest(r) for r in p95])==Path(held95).read_bytes(),'F95 replay')
    p96=fresh_new(root,cache,natural,aux,panels,dict(extra,f94=p94,f95=p95))
    require(c.canonical([c.row_manifest(r) for r in p96])==(Path(cache)/'f96-identities.json').read_bytes(),'F96/F97 replay')
    p98=fresh_new(root,cache,natural,aux,panels,dict(extra,f94=p94,f95=p95,f96=p96))
    parts=dict(f98_validation=p98[:900],f98_test=p98[900:])
    ids={k:[c.row_manifest(r) for r in rs] for k,rs in parts.items()}
    fit=natural+[r for b in groups('fit') for r in b+clauses(b)]
    historic=p94+p95+p96+[r for rs in extra.values() for r in rs]
    mnli=prior.load_pinned(Path(cache)/'f96-mnli-identities.json',prior.MNLI_IDS)
    historic_ids=[c.row_manifest(r) for r in historic]+[r for rs in mnli.values() for r in rs]
    for k,rs in parts.items():
        require(len(rs)==900 and [r['label'] for r in rs]==[0,1,2]*300,'balanced fresh holdout')
        quarantine(fit,ids[k],c)
        quarantine(rs,historic_ids,c)
    quarantine(parts['f98_test'],ids['f98_validation'],c)
    return parts,ids

def preflight(root,cache,held94,held95):
    natural,panels,old=prior.preflight(root,cache,held94,held95)
    require(hash_rows(old)==F97_MANIFEST,'F97 fitting manifest')
    parts,ids=isolate(root,cache,natural,panels,held94,held95)
    return natural,panels,dict(old,foundation=98,previous_manifest=F97_MANIFEST,
        fresh_holdout_sha256=hash_rows(ids),fresh_holdout_counts={k:len(v) for k,v in ids.items()},
        objectives=['low_rate_symmetric_margin','low_rate_symmetric_margin_with_clause_distillation'])
