"""Recount raw F90 outputs and bind the F89 comparison to retained evidence."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from audit90 import run
from calibrate88 import require

SOURCE = 'c6db1196e1b9989ca4b7e9f103b1e4977fc50427'
ARCHIVE = '1ca51dfe4fc7387d917dbce242ced6988b83bf2a71bd977f3cd8212538b87fef'


def recount(y,p):
    matrix = np.bincount(3*y+p,minlength=9).reshape(3,3)
    return dict(confusion=matrix.tolist(),correct=int(matrix.trace()),
                predictions=matrix.sum(axis=0).tolist(),
                complete=int((y==p).reshape(-1,3).all(axis=1).sum()))


def close(old,history,reference,new):
    manifest = (new/'SHA256SUMS').read_bytes()
    require(hashlib.sha256(manifest).hexdigest()==ARCHIVE,'archive pin')
    hashes = {}
    for line in manifest.decode().splitlines():
        sha,name = line.split()
        require(hashlib.sha256((new/name).read_bytes()).hexdigest()==sha,'digest '+name)
        hashes[name] = sha
    require((new/'source.txt').read_text().strip()==SOURCE,'source')
    result = run(old,history,reference,new)
    meta = json.loads((new/'metadata.json').read_bytes())
    require(meta['modes']==['frozen','parent','mild','guarded'] and
            meta['optimizer_updates']==0 and meta['promotion'] is False,'scope')
    panel = meta['panels']['control']
    y = np.array(list(panel['labels']),dtype=int)
    h = np.array(list(panel['high']),dtype=int)
    require(len(y)==3072 and (np.sort(y.reshape(-1,3),axis=1)==[0,1,2]).all(),'balanced triples')
    raw = {}
    for s in 'ab':
        data = base64.b64decode((new/(s+'_control.b64')).read_bytes(),validate=True)
        raw[s] = np.frombuffer(data,dtype='<f4').reshape(4,3072,3).astype(float)
    result['recount'] = {}
    for s,t in [('a','b'),('b','a')]:
        out = {}
        for mode,z in zip(meta['modes'],raw[s],strict=True):
            pred = z.argmax(axis=1)
            out[mode] = recount(y,pred)
            record = panel['seeds'][s]['scores'][mode]
            require(out[mode]['correct']==record['correct'] and
                    ''.join(map(str,pred))==record['pred'],'raw scores')
        parent,peer = raw[s][1],raw[t][2]
        mixed = 70*parent+30*peer
        mixed[:,0] -= 5*h
        p = parent.argmax(axis=1)
        q = np.where(p==peer.argmax(axis=1),p,mixed.argmax(axis=1))
        out['peer'] = recount(y,q)
        for name,key in [('parent','parent'),('peer','calibrated')]:
            original = result['control'][s]
            require(out[name]['correct']==original['report'][key]['correct'] and
                    out[name]['complete']==original['groups']['complete_triplets'][key],'peer recount')
        result['recount'][s] = out
    result['evidence'] = dict(run=50526953974,job=155904654957,source=SOURCE,
        retained='0cd7a760f3dea2cb9697a6b1bb4f5ff8d715e432',hashes=hashes,
        history='4e257e246e042e8eaf473a4bceab49d328dbaf9b',
        scores='5e87ed66b849ea9e8ce244eb0b38d1d7b0949593',
        reference='ef56fa4a0bbdf795b6ff21ade311739c73a3d2e5')
    result['decision'] = 'Reject the F89 peer rule. Both seeds lose reversed-role accuracy. No adapter or rule promoted.'
    result['limitations'] = [
        'Synthetic evaluation only. Each group shares a premise. Role reversals are neutral under the open-world convention.',
        'Lower overlap coincides with passive queries on active premises. Voice and overlap effects cannot be separated.',
        'Historical wrong-actor cases and new reversals are different tasks. A neutral prediction alone does not establish role understanding.',
        'Confusion rows are true labels, columns predictions, ordered entailment, neutral, contradiction. Subgroups overlap.']
    result['next_experiment'] = 'Measure paired changes with the same words and swapped roles across all labels, balancing voice and overlap separately. Keep F90 evaluation only.'
    return result


if __name__=='__main__':
    print(json.dumps(close(*map(Path,sys.argv[1:])),indent=2))
