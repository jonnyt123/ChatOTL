"""Disjoint length-enriched held-out evaluation; report actual denominators.
Matched targets are evaluated with sliding right-aligned windows. No corpus
concatenation to manufacture long documents. One random target per story
per stratum, plus optional extra targets; bootstrap by document."""
import hashlib,json,math,random
import torch
def long_pool(root,tok,minimum,limit):
    rows=[json.loads(l) for l in (root/'remaining.jsonl').read_text().splitlines()]
    random.Random(190768+minimum).shuffle(rows)
    docs=[];ids=[];scanned=0
    for r in rows:
        scanned+=1
        # Exact tokenizer, no character length proxy.
        s=[257]+tok.encode(r['text'])+[259]
        if len(s)>minimum:
            docs.append(s);ids.append(r['id'])
            if len(docs)==limit:break
    return docs,{'minimum_context':minimum,'documents':len(docs),'ids':ids,'scanned':scanned,'population':len(rows),'sample_limit':limit,'ids_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
@torch.no_grad()
def paired(m,docs,lengths):
    m.eval();rng=random.Random(190091);out=[]
    for i,s in enumerate(docs):
        if len(s)<=max(lengths):continue
        end=rng.randrange(max(lengths),len(s))
        row={}
        for k in lengths:
            z=m(torch.tensor([s[end-k:end]]))[0,-1]
            row[str(k)]=float(-z.log_softmax(-1)[s[end]])
        out.append(row)
    assert out
    n=len(out);stats={}
    for k in lengths:
        key=str(k);v=sum(r[key] for r in out)
        stats[key]={'targets':n,'documents':n,'nll':v,'perplexity':math.exp(v/n)}
    # Paired differences, deterministic bootstrap confidence interval.
    a,b=str(lengths[-2]),str(lengths[-1]);d=[r[b]-r[a] for r in out]
    boot=sorted(sum(rng.choice(d) for _ in range(n))/n for _ in range(400))
    stats['paired_logloss_delta']={'long_minus_short':sum(d)/n,'bootstrap_95':[boot[10],boot[389]],'resampling_unit':'document'}
    return stats
