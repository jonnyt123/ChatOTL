"""F67 licensed corpus importer. No model updates, no customer conversations.
Retained output is a provenance/index manifest, not redistributed raw text.
Official split membership is preserved; exact sentence and pair leakage excluded.
"""
import collections,hashlib,heapq,json,pathlib,re,sys,unicodedata,urllib.request,zipfile
SNLI_URL='https://archive.nyu.edu/bitstream/2451/41728/2/snli_1.0.zip'
SNLI_ORIGINAL='https://nlp.stanford.edu/projects/snli/snli_1.0.zip'
SNLI_SHA='afb3d70a5af5d8de0d9d81e2637e0fb8c22d1235c2749d83125ca43dab0dbd3e'
SNLI_SIZE=94550081
PAWS_REV='161ece9501cf0a11f3e48bd356eaa82de46d6a09'
PAWS_SHA={'train':'8dc9ad3e5f30ad9a86b290fe236d528ef23a5751fec9a35d99cbacf68ba277cf','validation':'7760d829453764ba342a6f562809a8ed21c2c3eec3fd9ffa544089f145d42f6d','test':'ae342ff12bb84b84b95f468abf5db6cb7c7bd578271299fe9c99be75b8132f4d'}
WIDTH=128
CAP={'train':3000,'validation':200,'test':200}
LABELS={'snli':('entailment','neutral','contradiction'),'paws':('not_paraphrase','paraphrase')}
PROVENANCE={
 'snli':{'version':'1.0','authors':'Samuel R. Bowman, Gabor Angeli, Christopher Potts, Christopher D. Manning; Stanford NLP Group','source':'https://nlp.stanford.edu/projects/snli/','license':'CC-BY-SA-4.0','license_url':'https://creativecommons.org/licenses/by-sa/4.0/','paper':'https://aclanthology.org/D15-1075/','official_archive':'https://archive.nyu.edu/handle/2451/41728','original_download':SNLI_ORIGINAL,'checksum_source':'https://huggingface.co/datasets/stanfordnlp/snli/blob/28d6eeaaec6b6c764041ddc461144bd0b272d1f5/dataset_infos.json','notes':'Human-written caption inference pairs; source Flickr30K. Research use only in this project; distribution obligations for source and derivatives must be reviewed before release.'},
 'paws':{'version':PAWS_REV,'authors':'Yuan Zhang, Jason Baldridge, Luheng He; Google LLC','source':'https://github.com/google-research-datasets/paws','license':'Publisher custom permissive data terms','license_url':'https://github.com/google-research-datasets/paws/blob/master/LICENSE','paper':'https://aclanthology.org/N19-1131/','notes':'PAWS-Wiki labeled_final only; word swapping/backtranslation with human annotation; no QQP. Wikipedia text provenance retained. No raw text redistributed by this experiment.'}}
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def digest(x):return hashlib.sha256(x).hexdigest()
def norm(x):return ' '.join(unicodedata.normalize('NFKC',x).casefold().split())
def sentkey(x):return digest(norm(x).encode())
def pairkey(row):return digest(canonical(sorted([sentkey(row['a']),sentkey(row['b'])])))
def require(ok,message):
    if not ok:raise ValueError(message)
def filehash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def fetch(url,sha,path,cap,exact=None):
    path=pathlib.Path(path)
    if not path.exists():
        tmp=path.with_suffix('.partial')
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'ChatOTL-research/67'}),timeout=60) as src,tmp.open('wb') as dest:
                n=0
                for block in iter(lambda:src.read(1024*1024),b''):
                    n+=len(block);require(n<=cap,'download cap');dest.write(block)
            require(filehash(tmp)==sha and (exact is None or tmp.stat().st_size==exact),'source digest or size')
            tmp.replace(path)
        finally:tmp.unlink(missing_ok=True)
    require(path.stat().st_size<=cap and (exact is None or path.stat().st_size==exact) and filehash(path)==sha,'source digest or size')
    return dict(url=url,sha256=sha,bytes=path.stat().st_size)
def snli_rows(path,split):
    s={'train':'train','validation':'dev','test':'test'}[split]
    with zipfile.ZipFile(path) as z:
        member='snli_1.0/snli_1.0_'+s+'.jsonl'
        require(z.getinfo(member).file_size<2_000_000_000,'archive member cap')
        with z.open(member) as f:
            for i,line in enumerate(f):
                x=json.loads(line);label=x['gold_label']
                group=x['captionID'].split('#',1)[0];require(bool(group),'source image ID')
                yield dict(source='snli',split=split,index=i,id=x['pairID'],group=group,a=x['sentence1'],b=x['sentence2'],label=LABELS['snli'].index(label) if label in LABELS['snli'] else -1)
def paws_rows(path,split):
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as f:
        i=0
        for b in f.iter_batches(batch_size=2048,columns=['id','sentence1','sentence2','label']):
            for x in b.to_pylist():
                if x['label'] in (0,1):
                    yield dict(source='paws',split=split,index=i,id=str(x['id']),group='',a=x['sentence1'],b=x['sentence2'],label=x['label'])
                i+=1
def keys(row):return {sentkey(row['a']),sentkey(row['b'])}
def eligible(row):
    return all(isinstance(row[k],str) and 4<=len(row[k].encode())<=WIDTH and norm(row[k]) and '\x00' not in row[k] for k in ('a','b'))
def groupkey(row):return (row['source'],row['group']) if row['group'] else None
def quarantine(rows):
    s=set();g=set()
    for row in rows:
        s.update(keys(row))
        if groupkey(row):g.add(groupkey(row))
    return s,g
def select(rows,source,split,blocked,groups,cap):
    # Deterministic lowest hash per class, without retaining all candidate text.
    heaps=[[] for _ in LABELS[source]];seen=set();counts=collections.Counter()
    for row in rows:
        counts['scanned']+=1
        if not 0<=row['label']<len(heaps):counts['unresolved_label']+=1;continue
        if not eligible(row):counts['length_or_text']+=1;continue
        if keys(row)&blocked or (groupkey(row) and groupkey(row) in groups):counts['quarantined']+=1;continue
        k=pairkey(row)
        if k in seen:counts['duplicate_pair']+=1;continue
        seen.add(k);counts['eligible']+=1
        score=int(digest(canonical(['F67-v1',source,split,row['index'],row['id'],k])),16)
        item=(-score,-row['index'],row);h=heaps[row['label']]
        if len(h)<cap:heapq.heappush(h,item)
        elif item[:2]>h[0][:2]:heapq.heapreplace(h,item)
    require(all(len(h)==cap for h in heaps),f'{source}/{split} insufficient balanced rows: {[len(h) for h in heaps]}')
    out=[item[2] for h in heaps for item in sorted(h,key=lambda z:(-z[0],-z[1]))]
    return out,dict(counts)
def row_manifest(row):
    return {**{k:row[k] for k in ('source','split','index','id','group','label')},'sentence_sha256':[sentkey(row['a']),sentkey(row['b'])],'raw_pair_sha256':digest(canonical([row['a'],row['b']])),'unordered_pair_sha256':pairkey(row),'byte_lengths':[len(row['a'].encode()),len(row['b'].encode())]}
def build(read,history,cap=CAP):
    # Block entire official test and validation sets, including overlength text,
    # not merely the selected benchmark subset. Historical holdouts are excluded
    # from every new dataset split. Test is selected before validation.
    blocked=set(history);held={};selected={};counts={}
    for split in ('test','validation'):
        held[split]=quarantine(row for source in LABELS for row in read(source,split))
    used_sent=set(blocked);used_group=set()
    for split in ('test','validation','train'):
        blocked_split=set(used_sent);group_split=set(used_group)
        if split=='validation':
            blocked_split.update(held['test'][0]);group_split.update(held['test'][1])
        if split=='train':
            for s,g in held.values():blocked_split.update(s);group_split.update(g)
        for source in LABELS:
            name=source+'/'+split
            out,c=select(read(source,split),source,split,blocked_split,group_split,cap[split])
            selected[name]=out;counts[name]=c
            s,g=quarantine(out);blocked_split.update(s);group_split.update(g)
            used_sent.update(s);used_group.update(g)
    # Check no exact sentence, unordered pair, or known image-group leaks
    # between any selected source/split panels.
    allsets=[]
    for name,rows in selected.items():
        s,g=quarantine(rows);pairs={pairkey(z) for z in rows}
        require(len(pairs)==len(rows),'pair duplicate')
        require(not s&blocked,'historical leakage')
        for n,ps,pg,pp in allsets:
            require(not (s&ps or g&pg or pairs&pp),f'cross-panel overlap {name}/{n}')
        allsets.append((name,s,g,pairs))
    return selected,counts
def main(cache,out,history_path,challenge_path):
    cache=pathlib.Path(cache);cache.mkdir(parents=True,exist_ok=True);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    sources={'snli':fetch(SNLI_URL,SNLI_SHA,cache/'snli.zip',100_000_000,SNLI_SIZE)}
    for split,sha in PAWS_SHA.items():
        url=f'https://huggingface.co/datasets/google-research-datasets/paws/resolve/{PAWS_REV}/labeled_final/{split}-00000-of-00001.parquet'
        sources['paws/'+split]=fetch(url,sha,cache/('paws-'+split+'.parquet'),20_000_000)
    history_bytes=pathlib.Path(history_path).read_bytes();history_rows=json.loads(history_bytes)
    challenge_bytes=pathlib.Path(challenge_path).read_bytes()
    history={sentkey(z['text']) for z in history_rows if z['split']!='train'}|{sentkey(z['text']) for z in json.loads(challenge_bytes)}
    def read(source,split):
        return snli_rows(cache/'snli.zip',split) if source=='snli' else paws_rows(cache/('paws-'+split+'.parquet'),split)
    selected,counts=build(read,history)
    manifest=dict(schema='F67-corpus-v1',provenance=PROVENANCE,source_files=sources,historical_fixture_sha256=digest(history_bytes),historical_challenge_sha256=digest(challenge_bytes),historical_holdout_hashes=len(history),max_utf8_bytes=WIDTH,selection='deterministic per-class hash; official splits; full official heldout sentence/image quarantine; no raw text retained remotely',counts=counts,panels={k:[row_manifest(z) for z in a] for k,a in selected.items()},training_admission=0,optimizer_updates=0)
    (out/'manifest.json').write_bytes(canonical(manifest))
    # Local-only bytes: future learning independently reconstructs and compares
    # this manifest against the immutable retained acquisition commit.
    (out/'local-pairs.json').write_bytes(canonical(selected))
    print(json.dumps(dict(panels={k:len(z) for k,z in selected.items()},sources=sources,manifest_sha256=filehash(out/'manifest.json'))),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
