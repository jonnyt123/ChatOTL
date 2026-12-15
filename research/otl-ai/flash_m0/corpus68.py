"""F68 additional licensed data; HANS is evaluation-only.
All MNLI training rows from written nonfiction genres; never ingest customer
or conversational data. Official dev splits remain named matched/mismatched."""
import pathlib,json,sys,collections,heapq
import corpus67 as c
REV='da70db2af9d09693783c3320c4249840212ee221'
HREV='8f107047d34fdfb57abfde38ec5196d63f7dee33'
FILES={
 'train':'1c1de03640b168e410aabfca19e7cc2f3dfcd7f0e126e935674e56fb102c4529',
 'validation_matched':'350c26950b55f460b50d36c76aef87d64b49c78812d7abf7bf97e5fede10f186',
 'validation_mismatched':'6b0e1231cebedd255000a7d1732af37ad0500902239db625e231ed77c0c8f2f8'}
HANS_SHA='c23fa1a4c1268eb6caf91c96551fb16910a668c604aca717fa9012816ccbf93d'
F67_SHA='75c1aba51db009da6c1fe1c7313468a9a64c5c57047b7345698ed7dfa8017cc8'
GENRES={'train':('government','travel','slate'),'validation_matched':('government','travel','slate'),'validation_mismatched':('verbatim','oup','nineeleven')}
CAP={'train':600,'validation_matched':50,'validation_mismatched':50}
PROVENANCE={
 'mnli':dict(authors='Adina Williams, Nikita Nangia, Samuel R. Bowman',version='MultiNLI 1.0',revision=REV,source='https://courant.nyu.edu/~sbowman/multinli/',paper='https://aclanthology.org/N18-1101/',license='Open American National Corpus terms for selected nonfiction genres; original dataset has mixed licenses',license_url='https://huggingface.co/datasets/nyu-mll/multi_nli/blob/main/README.md',exclusions='Fiction, telephone, face-to-face and letters excluded. No raw text redistribution; research only pending derivative rights review.'),
 'hans':dict(authors='Tom McCoy, Ellie Pavlick, Tal Linzen',source='https://github.com/tommccoy1/hans',paper='https://aclanthology.org/P19-1334/',license='MIT',revision=HREV,mirror='https://huggingface.co/datasets/tasksource/hans',notes='Mirror test split only; generated diagnostic benchmark, not naturally occurring text. No HANS training data used.')}
def mnli(path,split):
    import pyarrow.parquet as pq
    i=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=['premise','hypothesis','label','genre','promptID','pairID']):
        for z in batch.to_pylist():
            yield dict(source='mnli',split=split,index=i,id=z['pairID'],group=str(z['promptID']),genre=z['genre'],a=z['premise'],b=z['hypothesis'],label=z['label'])
            i+=1
def hans(path):
    import pyarrow.parquet as pq
    i=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=['sentence1','sentence2','labels']):
        for z in batch.to_pylist():
            yield dict(source='hans',split='test',index=i,id=str(i),group='',a=z['sentence1'],b=z['sentence2'],label=z['labels'])
            i+=1
def pick(rows,labels,cap,blocked,groups,genres=None):
    buckets={(g,k):[] for g in genres or ('',) for k in range(labels)}
    seen=set();counts=collections.Counter()
    for z in rows:
        counts['scanned']+=1
        key=(z.get('genre','') if genres else '',z['label'])
        if key not in buckets:counts['genre_or_label']+=1;continue
        if not c.eligible(z):counts['length']+=1;continue
        if c.keys(z)&blocked or (c.groupkey(z) and c.groupkey(z) in groups):counts['quarantined']+=1;continue
        pair=c.pairkey(z)
        if pair in seen:counts['duplicate']+=1;continue
        seen.add(pair);counts['eligible']+=1
        score=int(c.digest(c.canonical(['F68-v1',z['source'],z['split'],z['index'],pair])),16)
        item=(-score,-z['index'],z);h=buckets[key]
        if len(h)<cap:heapq.heappush(h,item)
        elif item[:2]>h[0][:2]:heapq.heapreplace(h,item)
    c.require(all(len(h)==cap for h in buckets.values()),f'insufficient balanced rows: {[(k,len(h)) for k,h in buckets.items()]}')
    return [z[2] for h in buckets.values() for z in sorted(h,key=lambda q:(-q[0],-q[1]))],dict(counts)
def build(read,hansread,blocked):
    # Exact sentence isolation across old selected corpus and all new panels.
    # Full new dev and diagnostic test sets excluded from new training.
    old=set(blocked);used=set(old);groups=set();selected={};counts={}
    held_h,_=c.quarantine(hansread())
    held_dev=set();held_groups=set()
    for split in ('validation_matched','validation_mismatched'):
        a,b=c.quarantine(read(split));held_dev.update(a);held_groups.update(b)
    selected['hans/test'],counts['hans/test']=pick(hansread(),2,300,used,set())
    a,b=c.quarantine(selected['hans/test']);used.update(a)
    for split in ('validation_mismatched','validation_matched','train'):
        block=used|held_h
        g=set(groups)
        if split=='train':block=block|held_dev;g.update(held_groups)
        if split=='validation_matched':
            a,b=c.quarantine(read('validation_mismatched'));block=block|a;g.update(b)
        key='mnli/'+split
        selected[key],counts[key]=pick(read(split),3,CAP[split],block,g,GENRES[split])
        a,b=c.quarantine(selected[key]);c.require(not a&used and not b&groups,'cross-panel leakage');used.update(a);groups.update(b)
    return selected,counts
def main(cache,old_local,old_pin,out):
    cache=pathlib.Path(cache);cache.mkdir(parents=True,exist_ok=True)
    old_local=pathlib.Path(old_local);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    raw=pathlib.Path(old_pin).read_bytes()
    c.require(c.digest(raw)==F67_SHA and raw==(old_local/'manifest.json').read_bytes(),'F67 corpus pin')
    old=json.loads(raw);rows=json.loads((old_local/'local-pairs.json').read_bytes())
    c.require(set(rows)==set(old['panels']),'old panels')
    blocked=set()
    for k,p in rows.items():
        c.require([c.row_manifest(z) for z in p]==old['panels'][k],'old rows')
        for z in p:blocked.update(c.keys(z))
    # All official F67 heldouts, not only sampled pairs.
    for split in ('validation','test'):
        for read in (c.snli_rows(cache/'snli.zip',split),c.paws_rows(cache/('paws-'+split+'.parquet'),split)):
            a,_=c.quarantine(read);blocked.update(a)
    import router66 as r
    import challenge66 as challenge
    a,b=r.training()
    blocked.update(c.sentkey(z['text']) for z in r.fixtures()+a+b+challenge.fixtures())
    source={}
    for split,sha in FILES.items():
        url=f'https://huggingface.co/datasets/nyu-mll/multi_nli/resolve/{REV}/data/{split}-00000-of-00001.parquet'
        source['mnli/'+split]=c.fetch(url,sha,cache/('mnli-'+split+'.parquet'),240_000_000)
    url=f'https://huggingface.co/datasets/tasksource/hans/resolve/{HREV}/data/test-00000-of-00001.parquet'
    source['hans/test']=c.fetch(url,HANS_SHA,cache/'hans-test.parquet',2_000_000)
    selected,counts=build(lambda s:mnli(cache/('mnli-'+s+'.parquet'),s),lambda:hans(cache/'hans-test.parquet'),blocked)
    manifest=dict(schema='F68-corpus-v1',parent_sha256=F67_SHA,provenance=PROVENANCE,source_files=source,blocked_sentence_hashes=len(blocked),genre_allowlist=GENRES,counts=counts,panels={k:[dict(c.row_manifest(z),genre=z.get('genre','')) for z in p] for k,p in selected.items()},optimizer_updates=0,training_admission=0)
    (out/'manifest.json').write_bytes(c.canonical(manifest));(out/'local-pairs.json').write_bytes(c.canonical(selected))
    print('F68_CORPUS',json.dumps(dict(counts={k:len(z) for k,z in selected.items()},sha256=c.filehash(out/'manifest.json'),source_files=source)),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
