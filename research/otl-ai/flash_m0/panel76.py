"""F76 evaluation-only quarantine expansion. Never optimize model weights."""
import collections
import json
import pathlib
import sys
import language75 as parent
import language73 as prior
import pairs69 as p
from model import require

KEY='snli/fresh76_dev'

def reconstruct(args):
    held,probe,schedules,scope=parent.inputs(args)
    # Reuse the prior exhaustive block builder, including every historical
    # panel (now including fresh73), all approved and scheduled training,
    # structural foils, fixtures, and source groups.
    rows=prior.fresh_inputs(args[:-1],args[-1],held,probe,schedules['bind'])
    require(len(rows)%3==0 and 32<=len(rows)//3<=120,'fresh coverage')
    counts=collections.Counter(z['label'] for z in rows)
    require(set(counts)=={0,1,2} and len(set(counts.values()))==1,'balanced labels')
    identities=[parent.d.c.row_manifest(z) for z in rows]
    old=scope['fresh']['identities']
    require(not {z['index'] for z in identities}&{z['index'] for z in old},'prior fresh index')
    require(not {z['group'] for z in identities}&{z['group'] for z in old},'prior fresh group')
    require(not {h for z in identities for h in z['sentence_sha256']}&{h for z in old for h in z['sentence_sha256']},'prior fresh sentence')
    manifest=dict(schema='F76-eval-quarantine-v1',panel=KEY,source='snli/validation',
                identities=identities,digest=p.digest(identities),count=len(rows),
                label_counts={str(k):v for k,v in counts.items()},historical_panels=sorted(held),parent_manifest=scope['manifest'],
                parent_trace=scope['traces']['bind'],prior_fresh_digest=scope['fresh']['digest'],
                optimizer_updates=0,training_admission=0,final_evaluation_admission=0,promotion=False)
    return held,probe,schedules,scope,rows,manifest

def panel(args):
    return reconstruct(args)[-1]

if __name__=='__main__':
    *args,out=sys.argv[1:]
    pathlib.Path(out).write_text(json.dumps(panel(args),sort_keys=True,indent=2,allow_nan=False)+'\n')
