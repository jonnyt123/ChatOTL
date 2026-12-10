from pathlib import Path
s=Path('factcopy24.py').read_text().replace('fact24-','fact24f-').replace("'factcopy24-v1'","'factcopy24-frozen-v1'")
a=s.index('EXTRA=v23.EXTRA');b=s.index('\nQID=',a);s=s[:a]+'EXTRA=v23.EXTRA'+s[b:]
a=s.index('def sample(rng):');b=s.index('def train(',a)
s=s[:a]+'''def generic_negative(rng,kind):
    p,a=generic(rng,SCHEMA_TRAIN,GENERIC_TRAIN, rng.randint(3,8));facts,q=parse(p);n=next(n for n,k,v in facts if n in q);k=next(k for ent,k,v in facts if ent==n and k in q);prefix,question=p.split(' ; question : ')
    if kind=='ambiguous':return prefix+' ; '+n+' '+k+' conflict'+str(rng.randrange(10**9))+' ; question : '+question,'<eos>'
    if kind=='missing':
        records={}
        for ent,key,v in facts:
            if ent==n and key==k:continue
            records.setdefault(ent,[]).extend([key,v])
        if n not in records:records[n]=[next(f for f in SCHEMA_TRAIN if f!=k),'value'+str(rng.randrange(10**9))]
        return '<bos> records : '+' ; '.join(' '.join([ent]+pairs) for ent,pairs in records.items())+' ; question : '+question,'<eos>'
    return p,a

def sample(rng):
    z=rng.random()
    if z<.10:return canonical(rng,'missing')
    if z<.20:return canonical(rng,'ambiguous')
    if z<.25:return canonical(rng,'two_entities')
    if z<.35:return generic_negative(rng,'ambiguous')
    if z<.45:return generic_negative(rng,'missing')
    if z<.58:return canonical(rng)
    if z<.72:return generic_negative(rng,'positive')
    return v23.sample(rng)
'''+s[b:]
s=s.replace('    m,opt,start=restore(out,resume)\n','    m,opt,start=restore(out,resume)\n    for name,param in m.named_parameters():param.requires_grad_(name.startswith(("evidence.","abstain.")))\n')
s=s.replace('lr=.0007','lr=.0015').replace('steps=2100','steps=2300').replace('default=2100','default=2300').replace('24000+step','24500+step')
s=s.replace('Batch 24 learned evidence-conditioned abstention, continued from Batch 23 optimizer state.','Batch 24 frozen-base learned abstention head, preserving exact Batch 23 generator.')
Path('factcopy24f.py').write_text(s)
