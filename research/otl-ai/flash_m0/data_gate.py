"""Fail-closed data candidate audit. Approval is deliberately not implemented.
Neither manifests nor passing mechanical checks grant training permission.
"""
import hashlib,json,pathlib,re,unicodedata,collections,itertools
def require(c,m):
    if not c:raise ValueError(m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def norm(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold(),re.UNICODE))
def words(s):return norm(s).split()
def features(s):
    w=words(s)
    return {tuple(w[i:i+3]) for i in range(len(w)-2)} if len(w)>=3 else {tuple(w)} if w else set()
def near(a,b):
    x,y=features(a),features(b)
    return bool(x and y and len(x&y)/len(x|y)>=.8)
def validate_manifest(root,m):
    require(m['schema']=='flash-candidate-v1','schema')
    require(m['source']=='OpenAssistant/oasst1','source not allowlisted')
    require(re.fullmatch('[a-f0-9]{40}',m['revision']) is not None,'immutable revision required')
    require(m['license']=='Apache-2.0','license not allowlisted')
    require(m['status']=='quarantine' and m['training_admission']==0 and m['final_evaluation_admission']==0,'approval not authorized')
    expected={'LICENSE','README.md','train.parquet','validation.parquet','metadata.json'}
    require(set(m['files'])==expected,'incomplete source bytes')
    for name,item in m['files'].items():
        p=root/name;require(p.is_file() and not p.is_symlink(),'missing or unsafe file')
        require(p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],'file integrity '+name)
    meta=json.loads((root/'metadata.json').read_text())
    require(meta['id']==m['source'] and meta['sha']==m['revision'] and meta['cardData']['license']=='apache-2.0','upstream metadata mismatch')
    license=(root/'LICENSE').read_text()
    require('Apache License' in license and 'Version 2.0' in license,'license text mismatch')
    return True

def audit_splits(rows,blocked=()):
    """Exact ID/group/source-text checks and indexed word-trigram Jaccard.
    Group namespace must identify original source tree, not assigned row ID.
    A zero result only covers the supplied records, not unavailable history.
    """
    seen=set();groups={};exact=collections.defaultdict(set);index=collections.defaultdict(list)
    feat=[];cross=set();blocked_hits=set();ids=[];cross_passages=collections.defaultdict(set)
    for r in rows:
        require(r['id'] not in seen,'duplicate id');seen.add(r['id'])
        require(r['split'] in ('train','validation','final_candidate'),'invalid split')
        require(bool(r['group']) and bool(r['source']),'missing provenance')
        g=(r['source'],r['group'])
        require(groups.setdefault(g,r['split'])==r['split'],'source group crosses split')
        texts=[r['prompt'],r['answer'],r['prompt']+'\n'+r['answer']]
        for s in texts:
            n=norm(s);require(bool(n),'empty normalized text')
            fs=features(s);i=len(feat);ids.append((r['id'],r['split']))
            for j in exact[n]:
                if ids[j][1]!=r['split']:cross.add(tuple(sorted((r['id'],ids[j][0]))))
            exact[n].add(i)
            w=words(s)
            for k in range(len(w)-31):
                passage=tuple(w[k:k+32])
                for j in cross_passages[passage]:
                    if ids[j][1]!=r['split']:cross.add(tuple(sorted((r['id'],ids[j][0]))))
                cross_passages[passage].add(i)
            candidates={j for f in fs for j in index[f]}
            for j in candidates:
                if ids[j][1]!=r['split'] and len(fs&feat[j])/len(fs|feat[j])>=.8:cross.add(tuple(sorted((r['id'],ids[j][0]))))
            for f in fs:index[f].append(i)
            feat.append(fs)
    # Also compare against quarantined Nano text, including exact normalized
    # strings and contiguous 32-word overlap (not just whole-string similarity).
    passages=collections.defaultdict(set)
    for i,r in enumerate(rows):
        for s in (r['prompt'],r['answer'],r['prompt']+'\n'+r['answer']):
            w=words(s)
            for k in range(len(w)-31):passages[tuple(w[k:k+32])].add(r['id'])
    count=0
    for s in blocked:
        n=norm(s)
        if not n:continue
        count+=1;fs=features(s);w=words(s)
        blocked_hits.update(ids[j][0] for j in exact.get(n,()))
        for j in {j for f in fs for j in index.get(f,())}:
            if len(fs&feat[j])/len(fs|feat[j])>=.8:blocked_hits.add(ids[j][0])
        for k in range(len(w)-31):blocked_hits.update(passages.get(tuple(w[k:k+32]),()))
    return {'rows':len(rows),'cross_split_pairs':len(cross),'cross_split_ids':sorted({i for p in cross for i in p}),
            'blocked_records_scanned':count,'blocked_ids':sorted(blocked_hits),'historical_clearance_complete':False,
            'training_admission':0,'final_evaluation_admission':0}

def quarantine_groups(rows,blocked=()):
    """Remove every sampled record in an implicated upstream conversation tree.
    Re-audit survivors; do not confuse sample cleanup with full source clearance.
    """
    blocked=list(blocked)
    initial=audit_splits(rows,blocked)
    bad=set(initial['cross_split_ids'])|set(initial['blocked_ids'])
    groups={(r['source'],r['group']) for r in rows if r['id'] in bad}
    survivors=[r for r in rows if (r['source'],r['group']) not in groups]
    final=audit_splits(survivors,blocked)
    require(final['cross_split_pairs']==0 and not final['blocked_ids'],'remaining leakage')
    return survivors,{'initial':initial,'final':final,'quarantined_group_count':len(groups),'excluded_records':len(rows)-len(survivors),'excluded_ids':sorted(r['id'] for r in rows if (r['source'],r['group']) in groups),'admitted':0}

def authorize_training(*args,**kwargs):
    raise PermissionError('Foundation52: independent review and historical clearance absent; real training is disabled')
