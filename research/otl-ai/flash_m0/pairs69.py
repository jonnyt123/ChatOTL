"""Order-sensitive and order-blind views of the same licensed training pairs."""
import collections
import hashlib
import random
import re
from corpus67 import canonical, require
from corpus68 import GENRES

ARMS = ('lexical_ce', 'context_ce', 'lexical_margin', 'context_margin')
STEPS, REPLAY = 2980, 20
# Two 128-position passes (local encoding and alignment comparison), eight pairs.
POSITIONS = 2 * 128 * 2 * 8
CAP = 49152000
SOURCES = {'snli': 3, 'mnli': 3, 'paws': 2}
NEG = set("no not never none nobody nothing neither nor without cannot hardly".split())
STOP = set("a an the in on at is are was were be been being of for and to by with that".split())
DIM = 14
VOCAB = 8192


def budget():
    total = len(ARMS) * (STEPS + REPLAY) * POSITIONS
    require(len(set(ARMS)) == len(ARMS) <= 4 and 0 < REPLAY < STEPS <= 6000
            and len(ARMS) * STEPS <= 24000 and total <= CAP, 'workload ceiling')
    return dict(arms=list(ARMS), primary=len(ARMS)*STEPS, replay=len(ARMS)*REPLAY,
                positions=total, position_cap=CAP, cpu_cap_seconds=43200)


def words(text):
    require(0 < len(text.encode()) <= 128, 'byte bounds')
    return re.findall(r"\w+(?:['’]\w+)?", text.lower()) or ['<punct>']


def negative(w):
    return w in NEG or w.endswith(("n't", "n’t"))


def overlap(row):
    a, b = (set(words(row[k])) for k in ('a','b'))
    return len(a & b) / len(b)


def view(a, b, context):
    # Exact token matches only. Repeated tokens lack a unique alignment.
    ids, features = [], []
    ca, cb = collections.Counter(a), collections.Counter(b)
    match = {i: b.index(w) for i,w in enumerate(a)
             if ca[w] == cb[w] == 1 and w not in STOP}
    for i,w in enumerate(a):
        ids.append(1 + int.from_bytes(hashlib.sha256(w.encode()).digest()[:4],'big') % VOCAB)
        f = [w in cb, w in STOP, negative(w), w.isdecimal(), min(ca[w],4)/4, min(cb[w],4)/4]
        order = [0.] * 8
        if context:
            order[:2] = [i/max(1,len(a)-1), any(negative(t) for t in a[max(0,i-3):i])]
            if i in match:
                j = match[i]
                # Relative displacement and shared words that switch sides
                # provide evidence for changed participant roles, not parse labels.
                cross = sum((k-i)*(v-j)<0 for k,v in match.items())
                order[2:] = [j/max(1,len(b)-1)-order[0], cross>0, cross/len(match),
                             i>0 and j>0 and a[i-1]==b[j-1],
                             i+1<len(a) and j+1<len(b) and a[i+1]==b[j+1],
                             any(negative(t) for t in b[max(0,j-3):j])]
        features.append(f+order)
    return ids,features


def encode(row, context):
    a,b = (words(row[k]) for k in ('a','b'))
    if not context:
        a,b = sorted(a),sorted(b)
    return view(a,b,context),view(b,a,context)


def plan(rows):
    pools = []
    for source,n in SOURCES.items():
        pool = rows[source+'/train']
        require(all(z['source']==source and z['split']=='train' and
                    (source!='mnli' or z['genre'] in GENRES['train']) and
                    type(z['label']) is int and 0<=z['label']<n for z in pool), 'source scope')
        for label in range(n):
            group = [z for z in pool if z['label']==label]
            require(len(group)==(1800 if source=='mnli' else 3000), 'class size')
            rng = random.Random(69000+len(pools))
            rng.shuffle(group)
            # Cover the MNLI class before revisiting its high-overlap half.
            # Matched positives prevent overlap alone from identifying negatives.
            if source=='mnli':
                hard = sorted(group,key=overlap,reverse=True)[:900]
                while len(group)<STEPS:
                    rng.shuffle(hard)
                    group.extend(hard)
            pools.append(group[:STEPS])
    return list(zip(*pools,strict=True))


def trace(batch):
    return [[z['source'],z['index'],z['label']] for z in batch]


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()
