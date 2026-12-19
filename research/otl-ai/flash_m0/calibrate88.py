"""Frozen log-score pooling and high-overlap calibration using validation only."""
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

HISTORY = '92bbc884faa59ba5071c0bb6e006b938923cd3bb884ab7e12d586713d81a442f'
MODES = ('frozen','parent','mild','guarded')
GROUPS = ('a','b','ab')
WEIGHTS = [(p,m,4-p-m) for p in range(5) for m in range(5-p)]
OFFSETS = tuple(range(-60,61,5))


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode(data,n):
    raw = base64.b64decode(data,validate=True)
    require(len(raw)==n*48,'score length')
    scores = list(struct.iter_unpack('<fff',raw))
    require(all(math.isfinite(x) for row in scores for x in row),'nonfinite scores')
    return {m:scores[i*n:(i+1)*n] for i,m in enumerate(MODES)}


def winner(row):
    return max(range(3),key=row.__getitem__)


def load_panel(folder,history,key):
    panel = history['panels'][key]
    y,h = panel['labels'],panel['high']
    require(len(y)==len(h) and set(y)==set('012') and set(h)<=set('01'),'labels')
    scores = {}
    for seed in 'ab':
        rows = decode((folder/(seed+'_'+key+'.b64')).read_bytes(),len(y))
        for m,z in rows.items():
            pred = ''.join(str(winner(row)) for row in z)
            require(pred==panel['seeds'][seed]['scores'][m]['pred'],'prediction identity')
        scores[seed] = rows
    return list(map(int,y)),list(map(int,h)),scores


def margins(scores,seeds,weights):
    require(seeds in GROUPS and tuple(weights) in WEIGHTS,'policy')
    active = [(scores[s][m],w) for s in seeds for m,w in zip(MODES[1:],weights,strict=True) if w]
    for i in range(len(active[0][0])):
        a,b,c = [sum(rows[i][k]*w for rows,w in active) for k in range(3)]
        yield ((a-max(b,c))/(4*len(seeds)),1 if b>=c else 2)


def predict(panel,policy):
    _,high,scores = panel
    offset = policy['offset']
    require(offset in OFFSETS,'offset')
    rows = margins(scores,policy['seeds'],policy['weights'])
    return [0 if v>=flag*offset/100 else alt for flag,(v,alt) in zip(high,rows,strict=True)]


def counts(y,h,pred):
    correct = false = missed = hard = 0
    for label,use,p in zip(y,h,pred,strict=True):
        correct += label==p
        if use:
            false += label!=0 and p==0
            missed += label==0 and p!=0
            hard += label!=0 and label==p
    return dict(correct=correct,false=false,missed=missed,hard=hard)


def feasible(r,baseline):
    return (r['false']<=baseline['false'] and r['missed']<=baseline['missed']
            and r['hard']>=baseline['hard'] and r['correct']>=baseline['correct'])


def fit(validation,seeds):
    y,h,scores = validation
    require(len(y)==9309 and sum(h)==1018,'validation coverage')
    parent = dict(seeds=seeds,weights=[4,0,0],offset=0)
    baseline = counts(y,h,predict(validation,parent))
    eligible = []
    for weights in WEIGHTS:
        rows = list(margins(scores,seeds,weights))
        subset = [(label,v,alt) for label,flag,(v,alt) in zip(y,h,rows,strict=True) if flag]
        ordinary = sum(label==(0 if v>=0 else alt) for label,flag,(v,alt) in zip(y,h,rows,strict=True) if not flag)
        for offset in OFFSETS:
            correct = false = missed = hard = 0
            for label,v,alt in subset:
                p = 0 if v>=offset/100 else alt
                correct += p==label
                false += p==0 and label!=0
                missed += p!=0 and label==0
                hard += p==label and label!=0
            r = dict(correct=ordinary+correct,false=false,missed=missed,hard=hard)
            if feasible(r,baseline):
                rank = (missed>=baseline['missed'], -r['correct'], false, missed, -hard,
                        abs(offset),sum(w>0 for w in weights),weights,offset)
                eligible.append((rank,dict(seeds=seeds,weights=list(weights),offset=offset),r))
    require(eligible,'missing parent fallback')
    _,policy,r = min(eligible,key=lambda x:x[0])
    require(counts(y,h,predict(validation,policy))==r,'selection replay')
    return dict(policy=policy,validation=r,parent=baseline,feasible=len(eligible),tested=len(WEIGHTS)*len(OFFSETS))


def history_from(path):
    raw = path.read_bytes()
    require(digest(raw)==HISTORY,'F87 reference')
    return json.loads(raw)


def main(folder,history,out):
    validation = load_panel(folder,history_from(history),'validation')
    result = {s:fit(validation,s) for s in GROUPS}
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
