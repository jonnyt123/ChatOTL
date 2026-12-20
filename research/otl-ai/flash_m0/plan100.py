"""F100: isolated natural holdouts, frozen fitting schedule and pair-specific correction."""
from pathlib import Path
import plan99 as old
from plan99 import SEEDS,MODES,STEPS,REPLAY,POSITIONS,GENRES,CAP,clauses,groups,hash_rows,plan,pick,acquire,quarantine,LR
from corpus86 import c,load,require
from panel94 import fresh_new
F99_MANIFEST='76c5f300b16f8144f35e2eac5aec2c50d6b93447c5743f2cf6be5546f80b5ab6'
F99_IDS='ae207fa17d88f24c96acaedd5102d579d884ec8b4b453fc1ce64790512df5bce'
F99_RESULTS='98caf56e1fa1c083501c33e2e9390f20c6d39036f91f31c15da15de30a251e1a'

def prepare(root,cache,held94,held95):
    natural,panels,manifest,ids=old.prepare(root,cache,held94,held95)
    require(hash_rows(manifest)==F99_MANIFEST,'F99 immutable manifest')
    require(hash_rows(ids['f99-identities.json'])==F99_IDS and c.canonical(ids['f99-identities.json'])==(Path(cache)/'f99-identities.json').read_bytes(),'F99 holdout replay')
    _,aux,_,_=load(root,cache)
    keys=('fresh_validation','fresh_test','f94','f95','f96','f98_validation','f98_test','f99_validation','f99_test','mnli_validation','mnli_test')
    historic={k:panels[k] for k in keys}
    history=[c.row_manifest(r) for rs in historic.values() for r in rs]
    p=fresh_new(root,cache,natural,aux,panels,historic)
    parts=dict(f100_validation=p[:900],f100_test=p[900:])
    inventory={k:[c.row_manifest(r) for r in rs] for k,rs in parts.items()}
    fit=natural+[r for b in groups('fit') for r in b+clauses(b)]
    excluded=quarantine(fit,history,c)
    for k,rs in parts.items():
        require(len(rs)==900 and [r['label'] for r in rs]==[0,1,2]*300,'fresh balance')
        quarantine(fit,inventory[k],c)
        quarantine(rs,history,c)
    quarantine(parts['f100_test'],inventory['f100_validation'],c)
    panels.update(parts)
    ids['f100-identities.json']=inventory
    return natural,panels,dict(manifest,foundation=100,previous_manifest=F99_MANIFEST,
        excluded_f99=F99_IDS,excluded_inventory=list(excluded),fresh_holdout_sha256=hash_rows(inventory),
        fresh_holdout_counts={k:len(v) for k,v in inventory.items()},
        objectives=['pair_only_balanced','pair_only_retention_weighted'],max_logit_correction=.75,
        entailment_prediction_invariant=True,sidecar_parameters=4865),ids

def preflight(*args):
    natural,panels,manifest,_=prepare(*args)
    return natural,panels,manifest
