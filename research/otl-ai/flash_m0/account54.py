"""Read-only candidate length accounting; fit only exact synthetic fixtures."""
import collections,hashlib,json,math,re
from hier54 import Hierarchical,fixture54,canonical
from acquire52 import verify
from count53 import count
from full_gate53 import texts
LIMITS=(256,512,1024)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
EXTRA={
 'private_key_marker':r'(?i)-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----',
 'token_like':r'\b(?:ghp_|github_pat_|sk_live_|sk_test_)[A-Za-z0-9_]{16,}\b',
 'obfuscated_email':r'(?i)\b[\w.+-]+\s*(?:\[at\]|\(at\))\s*[\w.-]+\s*(?:\[dot\]|\(dot\))\s*[a-z]{2,}\b',
 'ipv4_like':r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b',
 'payment_like':r'(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)',
 'sensitive_topic_extended':r'(?i)\b(?:doxx?ing|stalking|extortion|human trafficking|child exploitation|identity theft|credential theft|sexual exploitation|overdose|eating disorder|explosive device)\b',
}
PAT={k:re.compile(v) for k,v in EXTRA.items()}
def flag(r):
    s='\n'.join(texts(r)[:2]);return {k for k,p in PAT.items() if p.search(s)}
def extra_screen(rows):
    counts=collections.Counter();groups=set();direct=0
    for r in rows:
        f=flag(r)
        if f:direct+=1;counts.update(f);groups.add((r['source'],r['group']))
    kept=[r for r in rows if (r['source'],r['group']) not in groups]
    assert not any(flag(r) for r in kept)
    return kept,{'flag_counts':dict(counts),'direct_records':direct,'groups':len(groups),'excluded':len(rows)-len(kept),'survivors':len(kept),'survivor_ids_sha256':sha('\n'.join(sorted(r['id'] for r in kept))),'scope':'additional heuristic flags only; no approval'}
def histogram(lengths):
    h=collections.Counter(lengths);n=len(lengths);s=sorted(lengths)
    return {'count':n,'sum_positions':sum(lengths),'min':min(s),'max':max(s),'p50':s[math.ceil(n*.5)-1],'p90':s[math.ceil(n*.9)-1],'p95':s[math.ceil(n*.95)-1],'p99':s[math.ceil(n*.99)-1],'exact_histogram':dict(sorted(h.items())),'fits':{str(c):sum(k<=c for k in lengths) for c in LIMITS}}
def account54(rows,root):
    verify(root/'foundation51/flash-smoke-output')
    old=json.loads((root/'foundation51/flash-smoke-output/tokenizers.json').read_text())
    pairs={bytes(x) for x in old['pairs']['pairs']};assert len(pairs)==86
    tok=Hierarchical.fit([r for r in fixture54() if r['split']=='train'])
    kept,screen=extra_screen(rows)
    result={}
    for scope,data in [('foundation53_survivors',rows),('additional_screen_survivors',kept)]:
        result[scope]={}
        for split in ('train','validation'):
            subset=[r for r in data if r['split']==split];lengths={k:[] for k in ('bytes','pairs','hierarchical')};targets=collections.Counter();answer_bytes=0
            for r in subset:
                p,a=r['prompt'],r['answer'];pb,ab=len(p.encode()),len(a.encode());answer_bytes+=ab
                hp,ha=tok.encode(p),tok.encode(a)
                assert tok.decode(hp)==p and tok.decode(ha)==a
                for k,pt,at in [('bytes',pb,ab),('pairs',count(p,pairs),count(a,pairs)),('hierarchical',len(hp),len(ha))]:
                    lengths[k].append(pt+at+3);targets[k]+=at+1
            result[scope][split]={'answer_utf8_bytes':answer_bytes,'tokenizers':{k:{**histogram(v),'response_targets':targets[k]} for k,v in lengths.items()},
                'fit_all_tokenizers':{str(c):sum(max(v)<=c for v in zip(*lengths.values())) for c in LIMITS}}
    return {'scope':'read-only frozen tokenizer accounting; no real data fit, no text retained','hierarchical_manifest':tok.manifest(),'screen':screen,'distributions':result,
        'prospective_budget':{str(c):{'batch8_positions_per_full_update':8*c,'global_max_full_updates':min(24000,49152000//(8*c)),'per_arm_max_updates':6000,'equal_four_arm_full_updates':min(6000,49152000//(32*c))} for c in LIMITS},
        'training_admission':0,'final_evaluation_admission':0}
