"""Four matched targets per document; paired bootstrap uses document units."""
import math,random,torch
@torch.no_grad()
def paired(m,docs,lengths):
    m.eval();r=random.Random(2401536);rows=[]
    for s in docs:
        n=len(s)-max(lengths)
        if n<=0:continue
        positions=r.sample(range(max(lengths),len(s)),min(4,n))
        d={str(k):0. for k in lengths}
        for end in positions:
            for k in lengths:
                z=m(torch.tensor([s[end-k:end]]))[0,-1]
                d[str(k)]+=float(-z.log_softmax(-1)[s[end]])
        rows.append((len(positions),d))
    assert rows
    n=sum(t for t,_ in rows);stats={}
    for k in map(str,lengths):
        v=sum(d[k] for _,d in rows);stats[k]={'targets':n,'documents':len(rows),'nll':v,'perplexity':math.exp(v/n)}
    a,b=map(str,lengths[-2:]);delta=[(t,d[b]-d[a]) for t,d in rows]
    boot=[]
    for _ in range(800):
        rr=[r.choice(delta) for _ in delta];boot.append(sum(v for _,v in rr)/sum(t for t,_ in rr))
    boot.sort();stats['paired_logloss_delta']={'long_minus_short':sum(v for _,v in delta)/n,'bootstrap_95':[boot[20],boot[779]],'resampling_unit':'document'}
    return stats
