"""F70 train-only mining and fresh challenges from pinned public archives.

No rewritten or fabricated pairs. Only identities, hashes and provenance leave
the runner. All new labels come from official splits. Parse tags are training
targets extracted from the source parses, never inference features.
"""
import collections
import itertools
import json
import pathlib
import random
import re
import sys
import zipfile

import corpus67 as c
import corpus68 as d
import pairs69 as p
from corpus67 import require

AUDIT = 'a3ce01ca482135793326814d07005ba213eb340556afba93121e5d2d48a4f068'
CLOSURE = 'df259ee2cabb12073f9b2d37e84e5398fbe21b2d73055bbe1de13dca281f90e6'
STEPS = 5980
REPLAY = 20
SOURCES = ('snli', 'mnli', 'paws')
ARMS = ('lexical_ce','context_ce','lexical_split','context_split')
WIDTH = 64
POSITIONS = 8 * 2 * WIDTH * 2


def budget():
    total = len(ARMS)*(STEPS+REPLAY)*POSITIONS
    require(len(set(ARMS)) == len(ARMS) <= 4 and 0 < REPLAY < STEPS <= 6000 and
            len(ARMS)*(STEPS+REPLAY) <= 24000 and total <= 49152000,'budget')
    return dict(arms=list(ARMS),primary=len(ARMS)*STEPS,replay=len(ARMS)*REPLAY,
                positions=total,positions_per_update=POSITIONS,cpu_cap_seconds=43200)


def tokens(text):
    return tuple(re.findall(r"\w+(?:['’]\w+)?", text.lower()) or ['<punct>'])


def variants(t):
    yield t
    if len(t) >= 7:
        for i in range(len(t)):
            yield t[:i]+t[i+1:]


class Block:
    """Full sentences, punctuation-insensitive tokens, image/prompt groups.
    Also reject one-token substitutions/deletions against held-out sentences.
    """
    def __init__(self):
        self.sent=set()
        self.groups=set()
        self.tokens=set()
        self.near=set()

    def add_text(self,text,held=True):
        self.sent.add(c.sentkey(text))
        t=tokens(text)
        self.tokens.add(t)
        if held:
            self.near.update(variants(t))

    def add(self,rows,held=True):
        for z in rows:
            for k in ('a','b'):
                self.add_text(z[k],held)
            if c.groupkey(z):
                self.groups.add(c.groupkey(z))

    def excludes(self,z):
        if c.groupkey(z) in self.groups or c.keys(z)&self.sent:
            return True
        for k in ('a','b'):
            t=tokens(z[k])
            if t in self.tokens or any(v in self.near for v in variants(t)):
                return True
        return False


def allowed(z,source,split):
    require(source in SOURCES and split in ('train','test') and
            z['source']==source and z['split']==split,'official source and split')
    return (type(z['label']) is int and 0<=z['label']<p.SOURCES[source] and
            (source!='mnli' or z['genre'] in d.GENRES['train']) and c.eligible(z)
            and all(len(p.words(z[k]))<=WIDTH for k in ('a','b')))


def crossing(z):
    a,b=[p.words(z[k]) for k in ('a','b')]
    shared=[b.index(w) for w in a if w not in p.STOP and a.count(w)==b.count(w)==1]
    return shared!=sorted(shared)


def eligible(rows,source,split,block,counts):
    seen=set()
    for z in rows:
        counts['scanned']+=1
        if not allowed(z,source,split):
            counts['ineligible']+=1
            continue
        if block.excludes(z):
            counts['blocked']+=1
            continue
        key=c.pairkey(z)
        if key in seen:
            counts['duplicate']+=1
            continue
        seen.add(key)
        counts['eligible']+=1
        yield z


def challenge(rows,source,block):
    # Unseen official test rows with high overlap (SNLI) or crossings (PAWS).
    buckets=[[] for _ in range(p.SOURCES[source])]
    for z in eligible(rows,source,'test',block,collections.Counter()):
        if (p.overlap(z)>=.8 if source=='snli' else crossing(z)):
            buckets[z['label']].append(z)
    size=min(120,min(map(len,buckets)))
    require(size>=32,'fresh challenge coverage')
    for group in buckets:
        random.Random(70111).shuffle(group)
    return [z for group in buckets for z in group[:size]]


def cycle(pool,n,rng):
    require(n==0 or len(pool)*4>=n,'repetition cap')
    result=[]
    while len(result)<n:
        rng.shuffle(pool)
        result.extend(pool[:n-len(result)])
    return result


def mine_nli(rows,source,rng,stats):
    # Reserve matched-premise triples from the lower overlap pool. High
    # overlap strata balance all three labels, including exact containment.
    pools={name:[[],[],[]] for name in ('full','high','ordinary')}
    by_premise={}
    for z in rows:
        score=p.overlap(z)
        name='full' if score==1 else 'high' if score>=.8 else 'ordinary'
        pools[name][z['label']].append(z)
        if name=='ordinary':
            by_premise.setdefault(z['a'],{})[z['label']]=z
    stats['available']={k:list(map(len,v)) for k,v in pools.items()}
    triples=[[g[i] for i in range(3)] for g in by_premise.values() if len(g)==3]
    stats['complete_premises']=len(triples)
    rng.shuffle(triples)
    same=triples[:3000]
    require(len(same)>=500,'matched premises')
    selected={z['index'] for t in same for z in t}
    result=[('matched',t) for t in same]
    for name,cap in [('full',480),('high',1500),('ordinary',STEPS)]:
        groups=pools[name]
        if name=='ordinary':
            groups=[[z for z in g if z['index'] not in selected] for g in groups]
        n=min(cap,STEPS-len(result),4*min(map(len,groups)))
        if name=='ordinary':
            require(n==STEPS-len(result),'short natural pool')
        if name=='full':
            for g in groups:
                rng.shuffle(g)
                g.sort(key=crossing,reverse=True)
            groups=[g[:n] for g in groups]
        choice=[cycle(g,n,rng) for g in groups]
        result.extend((name,list(t)) for t in zip(*choice,strict=True))
    stats['strata']=dict(collections.Counter(name for name,_ in result))
    require(sum(stats['strata'].get(k,0) for k in ('full','high'))>=300,'hard coverage')
    rng.shuffle(result)
    return result


def mine_paws(rows,rng,stats):
    groups=[[],[]]
    for z in rows:
        groups[z['label']].append(z)
    stats['available']=list(map(len,groups))
    require(min(map(len,groups))>=STEPS//2,'PAWS diversity')
    picked=[cycle(g,STEPS,rng) for g in groups]
    stats['crossings']=[sum(map(crossing,g)) for g in picked]
    return [('paraphrase',list(t)) for t in zip(*picked,strict=True)]


def roles(parse,text):
    # Noun descendants of a clause's NP versus a VP's NP, and verbs.
    # These are noisy syntactic targets, not semantic agent/patient labels.
    stack=[]
    leaves=[]
    labels=[]
    for opening,leaf,closing in re.findall(r'\(([^()\s]+)|([^()\s]+)|(\))',parse or ''):
        if opening:
            stack.append(opening.split('-')[0])
        elif closing:
            if not stack:
                return None
            stack.pop()
        elif stack:
            tag=stack[-1]
            label=3 if tag.startswith('VB') else 0
            if tag.startswith(('NN','PRP')):
                for j in range(len(stack)-2,0,-1):
                    if stack[j]=='NP' and stack[j-1] in ('S','SQ','SINV','VP'):
                        label=2 if stack[j-1]=='VP' else 1
                        break
            for w in re.findall(r"\w+(?:['’]\w+)?",leaf.lower()):
                leaves.append(w)
                labels.append(label)
    return labels if not stack and leaves==p.words(text) else None


def annotate(cache,source,rows):
    import pyarrow.parquet as pq
    chosen={z['index']:z for z in rows}
    def attach(i,a,b):
        z=chosen[i]
        z['roles']=[roles(a,z['a']),roles(b,z['b'])]
    if source=='snli':
        with zipfile.ZipFile(cache/'snli.zip') as archive:
            with archive.open('snli_1.0/snli_1.0_train.jsonl') as src:
                for i,line in enumerate(src):
                    if i in chosen:
                        r=json.loads(line)
                        attach(i,r['sentence1_parse'],r['sentence2_parse'])
    else:
        start=0
        with pq.ParquetFile(cache/'mnli-train.parquet') as src:
            for b in src.iter_batches(columns=['premise_parse','hypothesis_parse']):
                for i in range(start,start+len(b)):
                    if i in chosen:
                        attach(i,b.column(0)[i-start].as_py(),b.column(1)[i-start].as_py())
                start+=len(b)
    counts=collections.Counter(x for z in chosen.values() for side in z['roles'] if side for x in side)
    require(all(counts[i]>100 for i in range(4)),'parse supervision coverage')
    return [counts[i] for i in range(4)]


def build(cache,oldlocal,newlocal,audit,closure,out):
    import router66 as r
    import challenge66
    cache,out=map(pathlib.Path,(cache,out))
    out.mkdir()
    require(c.filehash(audit)==AUDIT and c.filehash(closure)==CLOSURE,'F69 binding')
    a=json.loads(pathlib.Path(audit).read_bytes())
    require(a['optimizer_updates']==0 and a['promotion'] is False and len(a['hashes'])==24,'F69 audit')
    rows={}
    for parent,key in ((oldlocal,'manifest67'),(newlocal,'manifest68')):
        root=pathlib.Path(parent)
        require(c.filehash(root/'manifest.json')==a['scope'][key],'source manifest')
        manifest=json.loads((root/'manifest.json').read_bytes())
        local=json.loads((root/'local-pairs.json').read_bytes())
        for name,panel in local.items():
            identities=[c.row_manifest(z) if key=='manifest67' else dict(c.row_manifest(z),genre=z.get('genre','')) for z in panel]
            require(identities==manifest['panels'][name],'row provenance')
            rows[name]=panel
    def read(s,split):
        if s=='snli': return c.snli_rows(cache/'snli.zip',split)
        if s=='paws': return c.paws_rows(cache/f'paws-{split}.parquet',split)
        return d.mnli(cache/f'mnli-{split}.parquet',split)

    block=Block()
    x,y=r.training()
    for z in x+y+r.fixtures()+challenge66.fixtures():
        block.add_text(z['text'])
    for name,panel in rows.items():
        block.add(panel,not name.endswith('/train'))
    fresh={}
    for s in ('snli','paws'):
        fresh[s]=challenge(read(s,'test'),s,block)
        block.add(fresh[s])
    # Include every official held-out row, even excluded genres and lengths.
    for s in ('snli','paws'):
        for split in ('validation','test'):
            block.add(read(s,split))
    for split in ('validation_matched','validation_mismatched'):
        block.add(read('mnli',split))
    block.add(d.hans(cache/'hans-test.parquet'))
    # Previously approved PAWS training rows may be reused. Historical NLI
    # training sentences and groups stay blocked. Preserve every held-out key.
    allowed_paws={c.pairkey(z) for z in rows['paws/train']}
    stats={}
    selected={}
    streams={}
    for i,s in enumerate(SOURCES):
        rng=random.Random(70100+i)
        counts=collections.Counter()
        info=stats[s]={}
        pool=eligible(read(s,'train'),s,'train',block,counts)
        if s=='paws':
            # Prior PAWS training rows are still checked against the complete
            # holdout and near-duplicate lists before readmission.
            old=[z for z in rows['paws/train'] if not any(
                v in block.near for k in ('a','b') for v in variants(tokens(z[k])))]
            stream=mine_paws(itertools.chain(pool,old),rng,info)
        else:
            stream=mine_nli(pool,s,rng,info)
        info['scan']=dict(counts)
        streams[s]=stream
        unique={z['index']:z for _,group in stream for z in group}
        selected[s]=list(unique.values())
        info['unique']=len(unique)
        if s!='paws':
            info['unique_syntax_tags']=annotate(cache,s,selected[s])
        else:
            info['previously_selected']=sum(c.pairkey(z) in allowed_paws for z in selected[s])
        block.add(selected[s],False)
    schedule=[{'strata':[streams[s][i][0] for s in SOURCES],
               'ids':[z['index'] for s in SOURCES for z in streams[s][i][1]]} for i in range(STEPS)]
    identities={s:p.digest([dict(c.row_manifest(z),genre=z.get('genre',''),roles=z.get('roles')) for z in group])
                for s,group in selected.items()}
    fresh_ids={s:[c.row_manifest(z) for z in group] for s,group in fresh.items()}
    summary=dict(schema='F70-corpus-v1',parent_audit=AUDIT,source_pins={k:a['scope'][k] for k in ('manifest67','manifest68')},
                 attribution=a['scope']['attribution'],stats=stats,identities=identities,
                 fresh=fresh_ids,schedule_sha256=p.digest(schedule),budget=budget(),optimizer_updates=0,
                 training_admission=0,final_evaluation_admission=0,promotion=False)
    (out/'manifest.json').write_bytes(c.canonical(summary))
    (out/'local.json').write_bytes(c.canonical(dict(training=selected,schedule=schedule,fresh=fresh)))
    print('F70_CORPUS',json.dumps(dict(stats=stats,fresh={s:len(g) for s,g in fresh.items()},
          digest=c.filehash(out/'manifest.json'))),flush=True)


if __name__=='__main__':
    build(*sys.argv[1:])
