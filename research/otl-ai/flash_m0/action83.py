"""F83 learned action compatibility. Reuse the immutable F82 role encoder."""
import hashlib
import json
from functools import lru_cache
from itertools import takewhile
from pathlib import Path

from role82 import Encoder

ENCODER = '639b9359898bd40478b15239e4b453733349e8be73fb9cd606c891996e8a04df'
REG = 0.25


def load_encoder(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ENCODER:
        raise ValueError('F82 encoder fingerprint')
    return Encoder(json.loads(raw))


def stem(word):
    for ending in ('ing','ed'):
        if word.endswith(ending):
            root = word[:-len(ending)]
            if len(root)>2 and root[-1]==root[-2]:
                root = root[:-1]
            return root
    return word


@lru_cache(maxsize=8192)
def features(a,b):
    # No lexical identity, verb tables, gold roles, or evaluation labels.
    u,v = sorted((stem(a),stem(b)))
    n = sum(1 for _ in takewhile(lambda z:z[0]==z[1],zip(u,v)))
    vowels = str.maketrans('','','aeiou')
    x = [1.,float(a==b),float(u==v),float(u.translate(vowels)==v.translate(vowels)),
         float(u[:1]==v[:1]),float(u[:2]==v[:2]),float(u[-1:]==v[-1:]),
         n/max(1,len(u),len(v)),len(set(u)&set(v))/max(1,len(set(u)|set(v))),
         float(a.endswith('ing')==b.endswith('ing')),
         float(a.endswith('ed') or b.endswith('ed'))]
    return tuple(x+[x[i]*x[j] for i in range(1,len(x)) for j in range(i+1,len(x))])


def examples(rows,encoder):
    for r in rows:
        x,y = encoder.tag(r['a']),encoder.tag(r['b'])
        if x[:2]==y[:2]:
            yield features(x[2],y[2]), (1. if r['label']!=1 else -1.)


def fit(rows,encoder):
    import numpy as np
    data = list(examples(rows,encoder))
    if len(rows)!=5120 or len(data)!=2048 or sum(y for _,y in data)!=0:
        raise ValueError('action training scope')
    x,y = map(np.asarray,zip(*data))
    gram = x.T@x + REG*np.eye(x.shape[1])
    weights = np.linalg.solve(gram,x.T@y)
    residual = float(np.max(np.abs(gram@weights-x.T@y)))
    if not residual<1e-8:
        raise ValueError('ridge residual')
    return dict(weights=weights.tolist(),regularization=REG,examples=len(data),residual=residual)


def predict(encoder,state,premise,query):
    # Only suppress an answer when no directed clause supports the action.
    y = encoder.tag(query)
    if not all(y[:3]):
        return None
    margins = []
    for clause in premise[:-1].split('. '):
        x = encoder.tag(clause+'.')
        if not all(x[:3]):
            return None
        if x[:2]!=y[:2]:
            continue
        score = sum(w*f for w,f in zip(state['weights'],features(x[2],y[2]),strict=True))
        margins.append(score)
    return max(margins,default=-1.)


def apply(base,score,threshold):
    return 1 if score is not None and score<threshold else base
