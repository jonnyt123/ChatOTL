"""F101: preserve F100 holdouts and admit new disjoint validation/test panels."""
from pathlib import Path
import plan100 as old
from plan100 import SEEDS,MODES,STEPS,REPLAY,POSITIONS,GENRES,CAP,clauses,groups,hash_rows,plan,pick,acquire,quarantine,LR
from corpus86 import c,load,require
from panel94 import fresh_new
F100_MANIFEST='f249073bb94e26283835e9dfb0eab5bfc143f9d68a45f8b2adc4d1fe0ae38069'
F100_IDS='95814b2e2fcb5fb82495848dcc99d95ee9ab9cde60dc269e7698bce8d14a5f25'
F100_RESULTS='b071f5d48755ca3318d206381efb2d3a925d7a7c5e5f7e3a7fbcc7843efe019d'
FLIP_THRESHOLD=.25

def prepare(root,cache,held94,held95):
    natural,panels,manifest,ids=old.prepare(root,cache,held94,held95)
    require(hash_rows(manifest)==F100_MANIFEST,'F100 immutable manifest')
    require(hash_rows(ids['f100-identities.json'])==F100_IDS and c.canonical(ids['f100-identities.json'])==(Path(cache)/'f100-identities.json').read_bytes(),'F100 holdout replay')
    _,aux,_,_=load(root,cache)
    keys=('fresh_validation','fresh_test','f94','f95','f96','f98_validation','f98_test','f99_validation','f99_test','f100_validation','f100_test','mnli_validation','mnli_test')
    historic={k:panels[k] for k in keys}
    history=[c.row_manifest(r) for rs in historic.values() for r in rs]
    p=fresh_new(root,cache,natural,aux,panels,historic)
    parts=dict(f101_validation=p[:900],f101_test=p[900:])
    inventory={k:[c.row_manifest(r) for r in rs] for k,rs in parts.items()}
    fit=natural+[r for b in groups('fit') for r in b+clauses(b)]
    excluded=quarantine(fit,history,c)
    for k,rs in parts.items():
        require(len(rs)==900 and [r['label'] for r in rs]==[0,1,2]*300,'fresh balance')
        quarantine(fit,inventory[k],c)
        quarantine(rs,history,c)
    quarantine(parts['f101_test'],inventory['f101_validation'],c)
    panels.update(parts)
    ids['f101-identities.json']=inventory
    updated=dict(manifest,foundation=101,previous_manifest=F100_MANIFEST,
        excluded_f100=F100_IDS,excluded_inventory=list(excluded),fresh_holdout_sha256=hash_rows(inventory),
        fresh_holdout_counts={k:len(v) for k,v in inventory.items()},
        objectives=['balanced_flip_confidence','false_flip_cost_weighted_confidence'],
        flip_threshold_logit=FLIP_THRESHOLD,negative_weights=[1.,2.],clause_false_flip_weight=.25,
        initial_gate_bias=-1.,sidecar_parameters=4865)
    del updated['max_logit_correction']
    return natural,panels,updated,ids

def preflight(*args):
    natural,panels,manifest,_=prepare(*args)
    return natural,panels,manifest
