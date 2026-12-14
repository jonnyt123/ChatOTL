"""Independent evaluation intake. Generates an empty collection brief, never approvals.
Local validation establishes structure, not reviewer identity or trust.
"""
import json,pathlib,hashlib,re,collections,sys
from data_gate import norm
from full_gate53 import Join,grams
CATEGORIES=('everyday conversational response','simple instruction following','short writing','clarification','factual limitations and abstention','response termination')
def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def sha(v):return hashlib.sha256(canonical(v)).hexdigest()
def require(c,m):
    if not c:raise ValueError(m)
def validate_submission(rows):
    require(isinstance(rows,list) and len(rows)==300,'300 independently authored rows required')
    seen=set();families=set();ids=set();counts=collections.Counter();join=Join()
    for r in rows:
        require(set(r)=={'id','category','prompt','author_id','family','rubric','requires_ending','origin'},'row fields')
        require(r['origin']=='human-authored-independent','origin attestation required')
        require(r['category'] in CATEGORIES and r['requires_ending'] is True,'category or ending')
        require(all(isinstance(r[k],str) and r[k].strip() for k in ('id','prompt','author_id','family','rubric')),'missing field')
        require(r['id'] not in ids and r['family'] not in families,'duplicate ID or family')
        ids.add(r['id']);families.add(r['family']);n=norm(r['prompt']);g=grams(r['prompt'])
        require(bool(n) and n not in seen and not list(join.query(g)),'duplicate prompt');seen.add(n);join.add(g)
        counts[r['category']]+=1
    require(all(counts[c]==50 for c in CATEGORIES),'category imbalance')
    return {'submission_sha256':sha(rows),'counts':dict(counts),'authors':len({r['author_id'] for r in rows}),'structural_validation_only':True,'admitted':0}
def validate_reviews(rows,reviews):
    report=validate_submission(rows);expected={r['id']:r for r in rows};by=collections.defaultdict(set)
    for v in reviews:
        require(set(v)=={'submission_sha256','id','reviewer_id','approved','reason'},'review fields')
        require(v['submission_sha256']==report['submission_sha256'] and v['id'] in expected,'review binding')
        require(isinstance(v['reviewer_id'],str) and bool(v['reviewer_id'].strip()) and v['reviewer_id'] not in {r['author_id'] for r in rows},'reviewer cannot be an author')
        require(v['reviewer_id'] not in by[v['id']] and v['approved'] is True and isinstance(v['reason'],str) and bool(v['reason'].strip()),'duplicate or unapproved review')
        by[v['id']].add(v['reviewer_id'])
    require(all(len(by[i])>=2 for i in expected),'two distinct reviews per prompt required')
    return {**report,'review_records':len(reviews),'identity_verified':False,'historical_overlap_verified':False,'admitted':0}
def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    brief={'scope':'empty intake for independent human authors; do not use generated templates','categories':{c:50 for c in CATEGORIES},'instructions':['Write original prompts independently of the development assistant, training corpus and prior Nano or Flash candidate panels.','Do not disclose personal or sensitive data. Include a concrete scoring rubric, one unique family per prompt and explicit required ending.','Two independent reviewers who are not authors must review all prompts before training.','Reviewer identity and source/leakage checks must be established separately. Structural validation cannot grant approval.','No outputs may be generated before final panel lock.'],'submission_fields':['id','category','prompt','author_id','family','rubric','requires_ending','origin'],'review_fields':['submission_sha256','id','reviewer_id','approved','reason'],'submitted':0,'reviewed':0,'admitted':0}
    for n,v in [('collection-brief.json',brief),('submissions.json',[]),('reviews.json',[])]:
        (out/n).write_text(json.dumps(v,indent=2)+'\n')
    return brief
if __name__=='__main__':prepare(pathlib.Path(sys.argv[1]))
