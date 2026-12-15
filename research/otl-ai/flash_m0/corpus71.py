"""Controlled binding exercises from licensed active clauses. No NLI relabeling."""
import collections
import json
import pathlib
import random
import sys
import zipfile

import corpus67 as c
import corpus68 as m
import corpus70 as parent
import pairs69 as p
from corpus67 import require

AUDIT='2d8bc3b5e1be5dd8fcd44b76a6c3468d111231bf1122f5822e9f5b3d39ab87e0'
CLOSURE='9a10e7930460a7264e54a12da95f88d6381d613cc80a35137575bb0899645b9e'
CORPUS='74b88b72ca5dddfee2ec0c9844df27f08b79f8412d5772f4d659e0c6dc2ec2c3'
ARMS=('lexical_pair','context_pair','lexical_bind','context_bind')
STEPS,REPLAY,POSITIONS=5980,20,2048
# Keep the same six natural NLI examples in each batch. One batch in six
# uses the remaining two slots for a paired structural comparison.
SLOTS=tuple(range(2,STEPS,6))
AUX={'is','are','was','were','be','been','being','has','have','had','does','do','did','can','will'}
BREAK={'and','or','by','with','at','for','from','to','of','in','near','who','that','which','on'}
PRONOUN=set('i me you he him she her we us they them it someone somebody nobody something everyone himself herself themselves'.split())


def budget():
    positions=len(ARMS)*(STEPS+REPLAY)*POSITIONS
    require(len(set(ARMS))==len(ARMS)<=4 and 0<REPLAY<STEPS and STEPS+REPLAY<=6000
            and len(ARMS)*(STEPS+REPLAY)<=24000 and positions<=49152000,'cap')
    return dict(arms=list(ARMS),primary=len(ARMS)*STEPS,replay=len(ARMS)*REPLAY,
                positions=positions,positions_per_update=POSITIONS,cpu_cap_seconds=43200)


def clause(text,tags):
    # Retain whole subject and object spans and drop a trailing adjunct.
    # Parse-derived positions are noisy. A foil denotes role change only.
    w=p.words(text)
    if not tags or len(tags)!=len(w) or tags.count(1)!=1 or tags.count(2)!=1:
        return
    i,j=tags.index(1),tags.index(2)
    verbs=[k for k in range(i+1,j) if tags[k]==3]
    if not verbs or i>5 or j-i>9 or not i<verbs[0]<=verbs[-1]<j:
        return
    v=verbs[-1]
    if w[v] in AUX or w[i]==w[j] or w[i] in PRONOUN or w[j] in PRONOUN:
        return
    if (w[i].endswith('s')!=w[j].endswith('s') or any(x in BREAK for x in w[:j+1])
            or w.count(w[i])!=1 or w.count(w[j])!=1 or any(tags[:i])):
        return
    if w[i] in p.STOP or w[j] in p.STOP or any(p.negative(x) for x in w[:j+1]):
        return
    positive=' '.join(w[:j+1])
    foil=' '.join(w[v+1:j+1]+w[i+1:v+1]+w[:i+1])
    if len(positive.encode())>128 or positive==foil or sorted(p.words(positive))!=sorted(p.words(foil)):
        return
    return dict(a=text,b=positive,foil=foil,verb=w[v],trimmed=j+1<len(w))


def identity(z):
    return dict(source=z['source'],index=z['index'],side=z['side'],split=z['split'],
                hashes=[c.sentkey(z[k]) for k in ('a','b','foil')],trimmed=z['trimmed'])


def candidates(row,split):
    require(row['source'] in ('snli','mnli') and row['split']==split and
            (row['source']!='mnli' or row['genre'] in m.GENRES['train']),'role source')
    for side,tags in zip(('a','b'),row['roles'],strict=True):
        z=clause(row[side],tags)
        if z:
            yield dict(z,source=row['source'],index=row['index'],side=side,split=split,group=row['group'])


def select(rows,split,block,cap,held_verbs=()):
    seen=set()
    result=[]
    for z in rows:
        require(z['split']==split,'binding split')
        if (split=='validation' and c.groupkey(z) in block.groups) or z['verb'] in held_verbs or block.excludes(dict(z,group='',b=z['foil'])) or block.excludes(dict(z,group='')):
            continue
        key=tuple(sorted((c.sentkey(z['b']),c.sentkey(z['foil']))))
        if key in seen:
            continue
        seen.add(key)
        result.append(z)
    rng=random.Random(71001)
    rng.shuffle(result)
    return result[:cap]


def official_dev(cache,block):
    # Fresh triplets use only human labels. The separate role check uses
    # untouched validation source sentences as premises.
    groups=collections.defaultdict(dict)
    checks=[]
    with zipfile.ZipFile(cache/'snli.zip') as src,src.open('snli_1.0/snli_1.0_dev.jsonl') as f:
        for i,line in enumerate(f):
            raw=json.loads(line)
            y=raw['gold_label']
            if y not in c.LABELS['snli']:
                continue
            row=dict(source='snli',split='validation',index=i,id=raw['pairID'],
                     group=raw['captionID'].split('#',1)[0],label=c.LABELS['snli'].index(y),
                     a=raw['sentence1'],b=raw['sentence2'])
            if not c.eligible(row) or block.excludes(row):
                continue
            groups[row['a']][row['label']]=row
            tags=[parent.roles(raw['sentence1_parse'],row['a']),parent.roles(raw['sentence2_parse'],row['b'])]
            checks.extend(candidates(dict(row,roles=tags),'validation'))
    triples=[[g[k] for k in range(3)] for g in groups.values() if len(g)==3]
    random.Random(71002).shuffle(triples)
    test=[z for group in triples[:180] for z in group]
    require(len(test)>=150,'development contrast coverage')
    block.add(test)
    probe=select(checks,'validation',block,160)
    require(len(probe)>=32,'structural coverage')
    return test,probe


def build(cache,local,newlocal,corpus,audit,closure,out):
    import router66 as r
    import challenge66
    cache,corpus,out=map(pathlib.Path,(cache,corpus,out))
    require(c.filehash(audit)==AUDIT and c.filehash(closure)==CLOSURE and
            c.filehash(corpus/'manifest.json')==CORPUS,'parent closure')
    a=json.loads(pathlib.Path(audit).read_bytes())
    require(len(a['hashes'])==25 and a['optimizer_updates']==0 and a['promotion'] is False,'parent disposition')
    old=json.loads((corpus/'local.json').read_bytes())
    block=parent.Block()
    x,y=r.training()
    for z in x+y+r.fixtures()+challenge66.fixtures():
        block.add_text(z['text'])
    for path in (local,newlocal):
        for name,rows in json.loads((pathlib.Path(path)/'local-pairs.json').read_bytes()).items():
            block.add(rows,not name.endswith('/train'))
    for rows in old['fresh'].values():
        block.add(rows)
    for rows in old['training'].values():
        block.add(rows,False)
    # Keep all historical and source test exclusions, including HANS.
    for split in ('validation_matched','validation_mismatched'):
        block.add(m.mnli(cache/f'mnli-{split}.parquet',split))
    for split in ('test','validation'):
        block.add(c.paws_rows(cache/f'paws-{split}.parquet',split))
    block.add(c.snli_rows(cache/'snli.zip','test'))
    block.add(m.hans(cache/'hans-test.parquet'))
    test,probe=official_dev(cache,block)
    # Only heldout signatures are required now. Rebuild the exact set from
    # those signatures, allowing previously authorized training rows.
    block.tokens.clear()
    block.sent.clear()
    # Block.near contains the full token tuple for every held-out sentence
    # as well as its deletion variants. Neither is cleared.
    block.add(c.snli_rows(cache/'snli.zip','validation'))
    for z in probe:
        for k in ('a','b','foil'):
            block.add_text(z[k])
    pool=(z for source in ('snli','mnli') for row in old['training'][source] for z in candidates(row,'train'))
    exercises=select(pool,'train',block,len(SLOTS))
    require(2*len(exercises)>=len(SLOTS),'training diversity')
    require(not {c.sentkey(z[k]) for z in exercises for k in ('a','b','foil')}&
            {c.sentkey(z[k]) for z in probe for k in ('a','b','foil')},'probe overlap')
    verbs={z['verb'] for z in exercises}
    recipe=dict(schema='F71-binding-v1',budget=budget(),parent_audit=AUDIT,parent_corpus=CORPUS,
                train_digest=p.digest(list(map(identity,exercises))),distinct=len(exercises),
                verb_types=len(verbs),trimmed=sum(z['trimmed'] for z in exercises),
                sources=dict(collections.Counter(z['source'] for z in exercises)),
                slots=list(SLOTS),probe=list(map(identity,probe)),unseen_probe_verbs=sum(z['verb'] not in verbs for z in probe),
                triplets=[c.row_manifest(z) for z in test],training_admission=0,optimizer_updates=0,promotion=False)
    out.mkdir()
    (out/'manifest.json').write_bytes(c.canonical(recipe))
    (out/'local.json').write_bytes(c.canonical(dict(exercises=exercises,probe=probe,test=test)))
    print('F71_CORPUS',c.filehash(out/'manifest.json'),len(exercises),len(probe),len(test),len(verbs),flush=True)


if __name__=='__main__':
    build(*sys.argv[1:])
