"""F102: continue disjoint evaluation while fixing confidence calibration."""
import math
from pathlib import Path
import plan101 as old
from plan101 import SEEDS,MODES,STEPS,REPLAY,POSITIONS,GENRES,CAP,clauses,groups,hash_rows,plan,pick,acquire,quarantine
from corpus86 import c,load,require
from panel94 import fresh_new

F101_RESULTS='f13a92193045d4c2274e2c5ddfdae7beeb7770eab7dcd4ddc92c8b5a1f1cebe0'
F101_IDS='95009dfcd9683407c0eb973504aca9995b2de7983392cb2b37c6962eecc034aa'
LR=.0012
THRESHOLDS={'control':0.0,'neutral':-math.log(2.0)}
def threshold(mode):
    require(mode in THRESHOLDS,'confidence mode')
    return THRESHOLDS[mode]

def prepare(root,cache,held94,held95,held101):
    natural,panels,manifest,ids=old.prepare(root,cache,held94,held95)
    f101=Path(held101).read_bytes()
    require(c.filehash(Path(held101))==F101_IDS,'F101 identity fingerprint')
    require(c.canonical(ids['f101-identities.json'])==f101,'F101 identity replay')
    _,aux,_,_=load(root,cache)
    keys=('fresh_validation','fresh_test','f94','f95','f96','f98_validation','f98_test','f99_validation','f99_test','f100_validation','f100_test','f101_validation','f101_test','mnli_validation','mnli_test')
    historic={k:panels[k] for k in keys}
    p=fresh_new(root,cache,natural,aux,panels,historic)
    parts={'f102_validation':p[:900],'f102_test':p[900:]}
    inventory={k:[c.row_manifest(r) for r in rs] for k,rs in parts.items()}
    fit=natural+[r for b in groups('fit') for r in b+clauses(b)]
    excluded=quarantine(fit,[c.row_manifest(r) for rs in historic.values() for r in rs],c)
    for k,rs in parts.items():
        require(len(rs)==900 and [r['label'] for r in rs]==[0,1,2]*300,'fresh balance')
        quarantine(fit,inventory[k],c)
        quarantine(rs,[c.row_manifest(r) for rr in historic.values() for r in rr],c)
    quarantine(parts['f102_test'],inventory['f102_validation'],c)
    panels.update(parts)
    ids['f102-identities.json']=inventory
    updated=dict(manifest,foundation=102,previous_manifest=hash_rows(manifest),
        excluded_f101=F101_IDS,excluded_inventory=list(excluded),
        fresh_holdout_sha256=hash_rows(inventory),
        fresh_holdout_counts={k:len(v) for k,v in inventory.items()},
        objectives=['calibrated_pair_flip_log_odds','cost_sensitive_false_flip_penalty'],
        flip_thresholds=THRESHOLDS,negative_weights=[1.,2.],
        initial_bias={'control':-1.0,'neutral':-1.0-math.log(2.0)},
        learning_rate=LR,sidecar_parameters=4865)
    return natural,panels,updated,ids

def preflight(*args):
    natural,panels,manifest,_=prepare(*args)
    return natural,panels,manifest
