"""F99 immutable rehearsal and isolated holdouts, reconstructed once per process."""
import json
from pathlib import Path
import plan97 as old
from plan97 import STEPS,REPLAY,POSITIONS,GENRES,CAP,clauses,groups,hash_rows,plan,pick,acquire,quarantine
from corpus86 import c,load,require
from panel89 import fresh,identities
from panel94 import fresh_new
from panel90 import build as f90
from panel91 import rows
from panel92 import build as f92
SEEDS=old.SEEDS
MODES=('control','neutral') # historical evaluator labels: shared versus routed
F98_MANIFEST='a658618659db44875ce048e95e61b2c4171fc310731ff07eb5203123b43cf6df'
F98_IDS='191c18eb303a7018700ee5d6acf4b881ca7cdf2e04c1084368a561869f99812e'
F98_RESULTS='69ff41571f233d869afed971b09f3d9a907ac656f6765387b1d49ea70592146c'
F97_MANIFEST='a954c1587bfc986e2ddfbe68c6ff6c34934697f4c1efa96015d721f9edb5003b'
LR=.00012

def prepare(root,cache,held94,held95):
    from score98 import mnli_eval
    cache=Path(cache)
    natural,panels,old_manifest=old.preflight(root,cache,held94,held95)
    require(hash_rows(old_manifest)==F97_MANIFEST,'F97 manifest')
    _,aux,_,_=load(root,cache)
    extra=fresh(root,cache,natural[:20400],aux,panels)
    require({k:identities(v) for k,v in extra.items()}==old_manifest['fresh89'],'F89 identity')
    p94=fresh_new(root,cache,natural[:20400],aux,panels,extra)
    require(c.canonical([c.row_manifest(r) for r in p94])==Path(held94).read_bytes(),'F94 replay')
    p95=fresh_new(root,cache,natural[:20400],aux,panels,dict(extra,f94=p94))
    require(c.canonical([c.row_manifest(r) for r in p95])==Path(held95).read_bytes(),'F95 replay')
    p96=fresh_new(root,cache,natural,aux,panels,dict(extra,f94=p94,f95=p95))
    require(c.canonical([c.row_manifest(r) for r in p96])==(cache/'f96-identities.json').read_bytes(),'F96/F97 replay')
    p98=fresh_new(root,cache,natural,aux,panels,dict(extra,f94=p94,f95=p95,f96=p96))
    parts98=dict(f98_validation=p98[:900],f98_test=p98[900:])
    ids98={k:[c.row_manifest(r) for r in rs] for k,rs in parts98.items()}
    require(hash_rows(ids98)==F98_IDS and c.canonical(ids98)==(cache/'f98-identities.json').read_bytes(),'F98 replay')
    manifest98=dict(old_manifest,foundation=98,previous_manifest=F97_MANIFEST,
        fresh_holdout_sha256=hash_rows(ids98),fresh_holdout_counts={k:len(v) for k,v in ids98.items()},
        objectives=['low_rate_symmetric_margin','low_rate_symmetric_margin_with_clause_distillation'])
    require(hash_rows(manifest98)==F98_MANIFEST,'F98 immutable manifest')
    p99=fresh_new(root,cache,natural,aux,panels,dict(extra,f94=p94,f95=p95,f96=p96,**parts98))
    parts99=dict(f99_validation=p99[:900],f99_test=p99[900:])
    ids99={k:[c.row_manifest(r) for r in rs] for k,rs in parts99.items()}
    fit=natural+[r for b in groups('fit') for r in b+clauses(b)]
    historic=p94+p95+p96+p98+[r for rs in extra.values() for r in rs]
    mnli=old.load_pinned(cache/'f96-mnli-identities.json',old.MNLI_IDS)
    history=[c.row_manifest(r) for r in historic]+[r for rs in mnli.values() for r in rs]
    excluded=quarantine(fit,history,c)
    for k,rs in parts99.items():
        require(len(rs)==900 and [r['label'] for r in rs]==[0,1,2]*300,'fresh balance')
        quarantine(fit,ids99[k],c)
        quarantine(rs,history,c)
    quarantine(parts99['f99_test'],ids99['f99_validation'],c)
    panels.update(extra,f90=f90(),f91=rows('test'),f92=f92(),f94=p94,f95=p95,f96=p96)
    external=mnli_eval(cache,natural,panels)
    ext_ids={k:[dict(c.row_manifest(r),genre=r['genre']) for r in rs] for k,rs in external.items()}
    require(c.canonical(ext_ids)==(cache/'f96-mnli-identities.json').read_bytes(),'MNLI replay')
    panels.update(external,**parts98,**parts99)
    manifest=dict(manifest98,foundation=99,previous_manifest=F98_MANIFEST,
        excluded_f98=F98_IDS,excluded_inventory=list(excluded),fresh_holdout_sha256=hash_rows(ids99),
        fresh_holdout_counts={k:len(v) for k,v in ids99.items()},
        objectives=['shared_residual','parent_class_routed_residual'],effective_learning_rate=LR,
        max_logit_correction=.75,margin_gate=2.,optimizer='native_adamw_foreach_false')
    ids={'f96-identities.json':[c.row_manifest(r) for r in p96],'mnli-identities.json':ext_ids,
         'f98-identities.json':ids98,'f99-identities.json':ids99}
    return natural,panels,manifest,ids

def preflight(*args):
    natural,panels,manifest,_=prepare(*args)
    return natural,panels,manifest
