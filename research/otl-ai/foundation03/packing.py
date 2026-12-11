"""Token-exact accounting and weighted, without-replacement document scheduling."""
import collections, heapq, math, random

def balanced_tokens(corpus, encode, bos, eos, weights, seed=0):
    groups=collections.defaultdict(list); rng=random.Random(seed)
    for source,key in corpus.db.execute("SELECT source,id FROM docs WHERE split='train' ORDER BY source,id"):groups[source].append(key)
    if set(groups)!=set(weights) or any(not math.isfinite(v) or v<=0 for v in weights.values()): raise ValueError('positive weights required for all sources')
    heap=[]
    for source,keys in groups.items():
        rng.shuffle(keys);heapq.heappush(heap,(0.0,source,0))
    while heap:
        _,source,consumed=heapq.heappop(heap);key=groups[source].pop()
        text=corpus.db.execute('SELECT body FROM docs WHERE id=?',(key,)).fetchone()[0]
        content=list(encode(text))
        if not content or any(type(i)!=int or i<0 for i in content) or bos in content or eos in content: raise ValueError('invalid encoded content or special token collision')
        ids=[bos,*content,eos];yield source,key,ids
        consumed+=len(ids)
        if groups[source]:heapq.heappush(heap,(consumed/weights[source],source,consumed))

def token_manifest(records):
    totals=collections.defaultdict(lambda:{'documents':0,'tokens_including_boundaries':0});seen=set()
    for source,key,ids in records:
        if key in seen:raise ValueError('duplicate document token accounting')
        seen.add(key);totals[source]['documents']+=1;totals[source]['tokens_including_boundaries']+=len(ids)
    return dict(totals)
