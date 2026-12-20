"""F96 source-balanced rehearsal from historically admitted SNLI and MNLI."""
import random,json
from pathlib import Path
from plan95 import preflight as prior,exclude,hash_rows,clauses,groups,POSITIONS,STEPS,REPLAY,BATCH,F94_IDS
SEEDS={'a':96031,'b':96067}
MODES=('control','neutral')
PARENT='c6887a6536d27e1a98f53844816d2008a5ddd164b83fc38ea9828296f32004b9'
F95_IDS='b166ee9ddecb89f71a2a86bc93247eda74043b64d8f21a102587c0258c4a2ba4'
GENRES=('government','travel','slate')
CAP=200


def acquire(cache):
    from corpus68 import FILES,REV
    from corpus67 import fetch
    for split,sha in FILES.items():
        fetch(f'https://huggingface.co/datasets/nyu-mll/multi_nli/resolve/{REV}/data/{split}-00000-of-00001.parquet',
              sha,Path(cache)/f'mnli-{split}.parquet',240_000_000)


def pick(stream,labels,blocked,blocked_groups,genres,cap,c):
    """Balanced unique-prompt rows; only prior trace identities admitted to fitting."""
    from collections import defaultdict
    pools=defaultdict(list)
    for r in stream:
        if r['genre'] not in genres or r['label'] not in (0,1,2):continue
        if labels is not None and r['index'] not in labels:continue
        if labels is not None:c.require(labels[r['index']]==r['label'],'trace label')
        if not c.eligible(r) or c.keys(r)&blocked or c.groupkey(r) in blocked_groups:continue
        if len(c.keys(r))!=2:continue
        pools[r['genre'],r['label']].append(r)
    used=set(blocked);images=set(blocked_groups);out=[]
    # Rare neutral contexts have first access to a prompt, not higher loss for C.
    for genre in genres:
        for y in (1,0,2):
            pool=pools[genre,y]
            pool.sort(key=lambda r:hash_rows(['F96',r['source'],r['split'],r['index'],r['id']]))
            count=0
            for r in pool:
                k,g=c.keys(r),c.groupkey(r)
                if k&used or g in images:continue
                out.append(r);used.update(k);images.add(g);count+=1
                if count==cap:break
            c.require(count==cap,f'MNLI inventory {genre}/{y}: {count}/{cap}')
    return out


def plan(seed,natural):
    rng=random.Random(SEEDS[seed])
    roles=list(range(len(groups('fit'))));triplets=list(range(1200))
    high=[[i for i in range(12000,16800) if natural[i]['label']==y] for y in range(3)]
    mnli={(g,y):[i for i in range(20400,len(natural)) if natural[i]['genre']==g and natural[i]['label']==y]
          for g in GENRES for y in range(3)}
    for p in [roles,triplets,*high,*mnli.values()]:rng.shuffle(p)
    if min(map(len,high))<2 or any(len(p)!=CAP for p in mnli.values()):raise ValueError('source inventory')
    batches=[]
    for i in range(STEPS):
        j=i//3;g=GENRES[i%3];other=GENRES[(i+1)%3]
        src=[mnli[g,y][j%CAP] for y in range(3)]+[mnli[other,1][j%CAP]]
        batches.append(dict(role=roles[i],natural=list(range(16800+3*triplets[i],16803+3*triplets[i]))
                            +[p[i%len(p)] for p in high]+src))
    return batches


def preflight(root,cache,held94,held95):
    from corpus86 import c,require,overlap,load
    from corpus68 import mnli,FILES,GENRES as SOURCE_GENRES,PROVENANCE
    from corpus84 import TRACE
    from panel89 import fresh
    from panel90 import build as f90
    from panel91 import rows
    from panel92 import build as f92
    root,cache=Path(root),Path(cache)
    snli,panels,info=prior(root,cache,held94)
    require(hash_rows(info)==PARENT,'F95 manifest')
    raw=Path(held95).read_bytes();require(c.digest(raw)==F95_IDS,'F95 identity hash')
    h95=json.loads(raw);h94=json.loads(Path(held94).read_bytes())
    fit=groups('fit');fitrows=[r for b in fit for r in b+clauses(b)]
    exclude(snli,fitrows,h95,c)
    _,aux,_,_=load(root,cache)
    fresh89=fresh(root,cache,snli,aux,panels)
    blocked={s for r in h94+h95 for s in r['sentence_sha256']}
    groups_block=set()
    for rs in [snli,aux,fitrows,rows('test'),f90(),f92(),*panels.values(),*fresh89.values(),
               c.snli_rows(cache/'snli.zip','validation'),c.snli_rows(cache/'snli.zip','test')]:
        for r in rs:blocked.update(c.keys(r))
    for split,sha in FILES.items():
        require(c.filehash(cache/f'mnli-{split}.parquet')==sha,'MNLI pinned source')
        if split!='train':
            k,g=c.quarantine(mnli(cache/f'mnli-{split}.parquet',split));blocked.update(k);groups_block.update(g)
    trace=root/'context_control_a/trace.json'
    require(c.filehash(trace)==TRACE,'F79 trace')
    labels={}
    for batch in json.loads(trace.read_bytes()):
        for src,i,y in batch:
            if src=='mnli':require(labels.setdefault(i,y)==y,'trace label conflict')
    require(len(labels)==16704,'MNLI historical trace inventory')
    selected=pick(mnli(cache/'mnli-train.parquet','train'),labels,blocked,groups_block,GENRES,CAP,c)
    require(len(selected)==1800 and len({c.groupkey(r) for r in selected})==1800,'MNLI coverage')
    require(not (set.union(*(c.keys(r) for r in selected))&blocked),'MNLI leakage')
    natural=snli+selected
    plans={s:plan(s,natural) for s in SEEDS}
    for p in plans.values():
        require(len({b['role'] for b in p})==STEPS,'role group diversity')
        for b in p:
            ids=b['natural']
            require(len(set(ids))==10 and [natural[j]['label'] for j in ids]==[0,1,2,0,1,2,0,1,2,1]
                    and all(overlap(natural[j]) for j in ids[3:6])
                    and [natural[j]['source'] for j in ids]==['snli']*6+['mnli']*4,'matched source balance')
    manifest=dict(parent=PARENT,fit=info['fit'],clauses=info['clauses'],excluded_f94=F94_IDS,excluded_f95=F95_IDS,
        excluded_rows=3600,excluded_images=1200,excluded_sentences=4800,
        mnli_provenance=PROVENANCE['mnli'],mnli_files=FILES,mnli_genres=list(GENRES),mnli_trace=TRACE,
        mnli_inventory=[dict(c.row_manifest(r),genre=r['genre']) for r in selected],
        fresh89={k:c.digest(c.canonical([c.row_manifest(r) for r in v])) for k,v in fresh89.items()},
        plans={s:hash_rows(p) for s,p in plans.items()},primary=2400,replay=32,positions=POSITIONS,
        primary_source_exposures_per_arm=dict(role=3600,snli=3600,mnli=2400,clauses=7200),
        mnli_primary_by_label=[600,1200,600],cpu_cap_seconds=3600)
    return natural,panels,manifest
