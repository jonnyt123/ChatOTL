"""F97 repeats F96's matched fitting schedule with explicit F96 holdout exclusion."""
import hashlib,json
from pathlib import Path
from plan96 import (SEEDS,MODES,STEPS,REPLAY,POSITIONS,GENRES,CAP,clauses,groups,
                    hash_rows,plan,pick,acquire,preflight as prior)
F96_MANIFEST='bc05379abebb03291e777e25f81bc63baddf021482b4ffc19336f9b1c20548cf'
F96_IDS='1fc4770626b26f0232c41cd801c85fd1fe7fe72054d94fde6fc67937ac12f64c'
MNLI_IDS='4d90f2df4b91325a0bd06f0cebfd7e2c7d068bfacf4e0b3c16fb1dc8c47666d5'

def load_pinned(path,expected):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=expected:raise ValueError('F96 holdout hash')
    return json.loads(b)

def quarantine(fit,held,c):
    ids={(r['source'],r['split'],r['index']) for r in held}
    groups={(r['source'],r['group']) for r in held if r['group']}
    sentences={v for r in held for v in r['sentence_sha256']}
    for r in fit:
        if c.keys(r)&sentences:raise ValueError('F96 holdout sentence leakage')
        if (r.get('source'),r.get('split'),r.get('index')) in ids:raise ValueError('F96 holdout row leakage')
        if (r.get('source'),r.get('group')) in groups:raise ValueError('F96 holdout group leakage')
    return len(ids),len(groups),len(sentences)

def preflight(root,cache,held94,held95):
    from corpus86 import c
    natural,panels,old=prior(root,cache,held94,held95)
    if hash_rows(old)!=F96_MANIFEST:raise ValueError('F96 fitting manifest')
    cache=Path(cache)
    snli=load_pinned(cache/'f96-identities.json',F96_IDS)
    mnli=load_pinned(cache/'f96-mnli-identities.json',MNLI_IDS)
    if len(snli)!=1800 or set(mnli)!={'mnli_validation','mnli_test'} or len(mnli['mnli_validation'])!=360 or len(mnli['mnli_test'])!=240:
        raise ValueError('holdout inventory')
    fit=natural+[r for b in groups('fit') for r in b+clauses(b)]
    inventory=quarantine(fit,snli+mnli['mnli_validation']+mnli['mnli_test'],c)
    return natural,panels,dict(old,foundation=97,previous_manifest=F96_MANIFEST,
        excluded_f96=F96_IDS,excluded_f96_mnli=MNLI_IDS,excluded_f96_inventory=list(inventory),
        objectives=['correct_parent_distillation','correct_parent_distillation_and_mistake_neutral'])
