"""Full-pool mechanical audit; no model fitting or approval.
Exact trigram Jaccard prefix join (threshold 4/5), plus 32-word passage checks.
Raw text remains in temporary runner storage. All heuristics are review flags.
"""
import collections, hashlib, math, re
from data_gate import norm, words, require

def texts(r):return (r['prompt'],r['answer'],r['prompt']+'\n'+r['answer'])
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def key32(w):
    for i in range(len(w)-31):
        yield hashlib.blake2b(' '.join(w[i:i+32]).encode(),digest_size=16).digest()
def grams(s):
    w=words(s)
    return {tuple(w[i:i+3]) for i in range(len(w)-2)} if len(w)>=3 else {tuple(w)} if w else set()
def prefix_len(n):return n-(4*n+4)//5+1
def similar(a,b):return bool(a and b and 5*len(a&b)>=4*len(a|b))

class Join:
    """Globally consistent lexicographic prefix ordering; no approximate LSH.
    Only matching prefix postings and length-compatible sets get compared.
    """
    def __init__(self):self.post=collections.defaultdict(list);self.sets=[]
    def query(self,fs):
        n=len(fs)
        if not n:return
        candidates={j for g in sorted(fs)[:prefix_len(n)] for j in self.post.get(g,())}
        for j in candidates:
            old=self.sets[j]
            if 5*min(n,len(old))>=4*max(n,len(old)) and similar(fs,old):yield j
    def add(self,fs):
        j=len(self.sets);self.sets.append(fs)
        for g in sorted(fs)[:prefix_len(len(fs))]:self.post[g].append(j)
        return j

# Conservative lexical screening; not a safety classifier, no claim of recall.
RULES={
 'email':r'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b',
 'phone_like':r'(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\w)',
 'credential_like':r'(?i)\b(?:api[_ -]?key|password|secret[_ -]?key|access[_ -]?token)\s*[:=]\s*\S{6,}',
 'government_id_like':r'\b\d{3}-\d{2}-\d{4}\b',
 'address_like':r'(?i)\b\d{1,6}\s+(?:[a-z]+\s+){1,4}(?:street|avenue|road|lane|drive|boulevard|court)\b',
 'sensitive_topic':r'(?i)\b(?:suicide|self.harm|pornography|sexual assault|rape|child abuse|terrorism|bomb making|malware|ransomware|phishing|credit card fraud|methamphetamine|fentanyl|cocaine|heroin|medical diagnosis|legal advice)\b',
 'link_or_code':r'(?i)https?://|www\.| triple backtick|'+r'\x60{3}',
}
COMPILED={k:re.compile(v) for k,v in RULES.items()}
def flags(r):
    s='\n'.join(texts(r)[:2])
    return {k for k,p in COMPILED.items() if p.search(s)}
def audit(rows,blocked):
    require(len({r['id'] for r in rows})==len(rows),'duplicate IDs')
    group_split={}
    for r in rows:
        g=(r['source'],r['group'])
        require(group_split.setdefault(g,r['split'])==r['split'],'cross-split group')
    # Index only validation and blocked text, scan training against them.
    # Separate within-split combined-text join detects duplicated dialogues.
    ref=Join();meta=[];exact=collections.defaultdict(set);passages=collections.defaultdict(set)
    def add(s,kind,rid):
        n=norm(s)
        if not n:return
        j=ref.add(grams(s));assert j==len(meta);meta.append((kind,rid))
        exact[n].add(j)
        for h in key32(words(s)):passages[h].add(j)
    for i,s in enumerate(blocked):add(s,'blocked',i)
    for r in rows:
        if r['split']=='validation':
            for s in texts(r):add(s,'validation',r['id'])
    cross=set();blocked_ids=set()
    for r in rows:
        for s in texts(r):
            hits=set(ref.query(grams(s)))|exact.get(norm(s),set())
            for h in key32(words(s)):hits.update(passages.get(h,()))
            for j in hits:
                kind,rid=meta[j]
                if kind=='blocked':blocked_ids.add(r['id'])
                elif r['split']=='train':cross.add((r['id'],rid))
    # Combined prompt/response duplication, within each split. Keep only
    # earliest canonical record, unless its group is otherwise quarantined.
    within=set();within_exact=set();within_near=set()
    for split in ('train','validation'):
        join=Join();seen={}
        for r in sorted((r for r in rows if r['split']==split),key=lambda r:r['id']):
            s=texts(r)[2];n=norm(s);fs=grams(s)
            is_exact=n in seen
            is_near=any(True for _ in join.query(fs))
            if is_exact or is_near:
                within.add(r['id'])
                if is_exact:within_exact.add(r['id'])
                else:within_near.add(r['id'])
            # Index all records, including removed ones: conservative chain exclusion.
            seen[n]=r['id'];join.add(fs)
    flag_counts=collections.Counter();flagged=set()
    for r in rows:
        f=flags(r)
        if f:flagged.add(r['id']);flag_counts.update(f)
    cross_ids={x for p in cross for x in p}
    bad=cross_ids|blocked_ids|within|flagged
    groups={(r['source'],r['group']) for r in rows if r['id'] in bad}
    survivors=[r for r in rows if (r['source'],r['group']) not in groups]
    report={'rows':len(rows),'cross_split_pairs':len(cross),'cross_split_records':len(cross_ids),
            'blocked_records_scanned':sum(bool(norm(s)) for s in blocked),'blocked_matches':len(blocked_ids),
            'within_split_exact_duplicate_records':len(within_exact),'within_split_near_duplicate_records':len(within_near),
            'lexical_flag_counts':dict(flag_counts),'lexical_flagged_records':len(flagged),
            'quarantined_groups':len(groups),'excluded_records':len(rows)-len(survivors),
            'surviving_by_split':dict(collections.Counter(r['split'] for r in survivors)),
            'survivor_ids_sha256':digest('\n'.join(sorted(r['id'] for r in survivors))),
            'excluded_ids_sha256':digest('\n'.join(sorted(r['id'] for r in rows if (r['source'],r['group']) in groups))),
            'historical_clearance_complete':False,'privacy_content_review_complete':False,
            'training_admission':0,'final_evaluation_admission':0}
    return survivors,report
