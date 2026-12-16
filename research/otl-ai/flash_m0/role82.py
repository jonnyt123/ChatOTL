"""Context-prototype tagger and pair features. No evaluation vocabulary or parse rules."""
from collections import Counter
from functools import lru_cache
from difflib import SequenceMatcher
from itertools import takewhile


def words(s):
    return s.lower().rstrip('.').split()


def representation(tokens,vocab):
    masked = [t if t in vocab else '*' for t in tokens]
    padded = ['^']*3+masked+['$']*3
    return [tuple(padded[i:i+7])+tuple(int(t in masked) for t in vocab)
            for i in range(len(tokens))]


def fit(annotations):
    counts = Counter(t for s in annotations for t in set(words(s)))
    vocab = sorted(t for t,n in counts.items() if n>=.33*len(annotations))
    seen = {}
    for s,labels in annotations.items():
        for x,y in zip(representation(words(s),vocab),labels,strict=True):
            seen.setdefault(x,Counter())[y]+=1
    return dict(vocab=vocab,prototypes=[(x,c.most_common(1)[0][0]) for x,c in sorted(seen.items())])


class Encoder:
    def __init__(self,state):
        self.state = state

    @lru_cache(maxsize=8192)
    def nearest(self,x):
        def distance(z):
            return sum(a!=b for a,b in zip(x,z[0],strict=True))
        return min(self.state['prototypes'],key=distance)[1]

    @lru_cache(maxsize=65536)
    def tag(self,text):
        tokens = words(text)
        labels = [self.nearest(x) for x in representation(tokens,self.state['vocab'])]
        return tuple(' '.join(t for t,y in zip(tokens,labels) if y==k) for k in range(1,5))

    def features(self,a,b):
        x,y = self.tag(a),self.tag(b)
        u,v = x[2],y[2]
        prefix = sum(1 for _ in takewhile(lambda pair: pair[0]==pair[1],zip(u,v)))
        return [int(x[0]==y[0]),int(x[1]==y[1]),int(x[3]==y[3]),
                int(u==v),min(prefix,5)/5,SequenceMatcher(None,u,v).ratio(),
                prefix/max(1,min(len(u),len(v))),int(u[:1]==v[:1])]
