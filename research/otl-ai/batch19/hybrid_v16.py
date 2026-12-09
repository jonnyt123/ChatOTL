"""Offline experimental continuation. Exact arithmetic is not neural inference."""
import argparse, hashlib, json, math, os, re, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file
import hybrid as h
import hybrid_v15 as v15
ROOT = Path(__file__).resolve().parent
STEPS = 320
TRAIN = {
    'calculate': ['double {a}', 'reduce {a} by {b}', 'evaluate {a} less {b}', 'tell me the sum of {a} and {b}', 'increase {a} by {b}', 'how many is {a} multiplied by {b}'],
    'retrieve': ['consult the local handbook about {topic}', 'point to the excerpt discussing {topic}', 'what is recorded about {topic}', 'give me the passage on {topic}', 'show the cited material regarding {topic}'],
    'greet': ['salutations', 'good to meet you', 'hello and good wishes', 'yo there', 'a pleasant morning', 'hi my friend', 'hey good evening', 'nice meeting you'],
    'unsupported': ['compose lyrics about {topic}', 'invent facts on {topic}', 'schedule an appointment about {topic}', 'post the notes about {topic}', 'modify {topic}', 'summarize all documents and email them', 'give advice about buying {topic}'],
}
CAL = {
    'calculate':['figure out 127 plus 94','calculate 81 times 2','subtract 16 from 210','sum of thirteen and forty'],
    'retrieve':['which guide discusses the full charge','where is the saved draft mentioned','cite evidence about private attachment URLs','find the invoice identifier policy'],
    'greet':['good evening to you','hiya friend','greetings my friend','hey, nice to meet you'],
    'unsupported':['create a logo for a device','erase my account','sing the notes about the invoice','book a hotel near the lake'],
}

def normalize(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().replace('−','-').replace('’',"'").split()).rstrip(' ?!.')

ONES = dict(zip('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(),range(20)))
TENS = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(),range(20,100,10)))
SCALES = {'billion':10**9,'million':10**6,'thousand':1000}

def number(s):
    s=s.strip()
    if re.fullmatch(r'[+-]?[0-9]{1,12}',s): return int(s)
    if '-' in s and re.search(r'(?<![a-z])-|-(?![a-z])',s):return None
    words=s.replace('-',' ').split()
    sign=1
    if words and words[0] in ('negative','minus','positive'):
        sign=-1 if words.pop(0) in ('negative','minus') else 1
    if not words or len(words)>32: return None
    def small(ws):
        if len(ws)>=2 and ws[1]=='hundred' and ws[0] in ONES and 1<=ONES[ws[0]]<=9:
            base=100*ONES[ws[0]]; ws=ws[2:]
            if ws[:1]==['and']:
                ws=ws[1:]
                if not ws:return None
            if not ws:return base
        else: base=0
        if len(ws)==1 and ws[0] in ONES:return base+ONES[ws[0]] if not(base and ws[0]=='zero') else None
        if ws and ws[0] in TENS:
            if len(ws)==1:return base+TENS[ws[0]]
            if len(ws)==2 and ws[1] in ONES and 1<=ONES[ws[1]]<=9:return base+TENS[ws[0]]+ONES[ws[1]]
        return None
    total=0; group=[]; last=10**12
    for word in words:
        if word in SCALES:
            scale=SCALES[word]; value=small(group)
            if scale>=last or value is None or value==0:return None
            total+=scale*value;last=scale;group=[]
        else:group.append(word)
    if group[:1]==['and'] and total:group=group[1:];
    if group:
        value=small(group)
        if value is None:return None
        total+=value
    elif not total or words[-1]=='and':return None
    return sign*total if total<10**12 else None

BINARY = [
    (r'(?:the )?(?:sum|total) of (.+?) and (.+)', '+'),
    (r'add (.+?) (?:to|and) (.+)', '+'),
    (r'increase (.+?) by (.+)', '+'),
    (r'(?:the )?(?:difference) between (.+?) and (.+)', '-'),
    (r'(?:reduce|decrease) (.+?) by (.+)', '-'),
    (r'(?:take|subtract) (.+?) (?:away )?from (.+)', 'reverse'),
    (r'(?:the )?product of (.+?) and (.+)', '*'),
    (r'multiply (.+?) by (.+)', '*'),
    (r'(.+?) (?:multiplied by|times) (.+)', '*'),
    (r'(.+?) (?:plus|added to) (.+)', '+'),
    (r'(.+?) (?:minus|less) (.+)', '-'),
]

def exact(s):
    if len(s)>700:return None
    s=normalize(s)
    old=v15.exact(s)
    if old is not None:return old
    s=re.sub(r'^(?:(?:please )?(?:tell me|calculate|compute|evaluate|work out|what is|how much is|find the result of) )','',s,count=1)
    for pattern,op in BINARY:
        m=re.fullmatch(pattern,s)
        if not m:continue
        a,b=map(number,m.groups())
        if a is None or b is None:continue
        return a+b if op=='+' else a*b if op=='*' else b-a if op=='reverse' else a-b
    m=re.fullmatch(r'(double|twice|triple|three times) (.+)',s)
    if m:
        a=number(m[2]);return None if a is None else a*(2 if m[1] in ('double','twice') else 3)
    return None

# Controlled normalization of morphological variants; no ungrounded document generation.
STOP=h.STOP|set('tell show find locate consult look up search cite source sources record records guide guides manual manuals handbook documentation document documents notes passage excerpt material evidence section discusses discussing regarding covers covered mentions mentioned says say please give read point local explain explains which what information about report reports documented requirement requirements'.split())
ALIASES = {'account':'account','authorization':'authorization','authorisation':'authorization','authorized':'authorized','authenticate':'authentication','authenticated':'authentication','authentication':'authentication','indexing':'index','indexed':'index','indexes':'index','transcripts':'transcript','retrying':'retry','retried':'retry','retries':'retry','stored':'storage','storing':'storage','shipment':'shipping','shipments':'shipping','shipped':'shipping','uploads':'upload','uploaded':'upload','uploading':'upload','attachments':'attachment','files':'file','policies':'policy','addresses':'address','exports':'export','exported':'export','saves':'save','saved':'save','saving':'save','payments':'payment','identifiers':'identifier','owners':'owner','ownership':'owner'}
CUE=re.compile(r'\b(?:according to|handbook|manual|reference|source|documents?|documentation|notes|passage|evidence|look\s*up|search|find|procedure|documented|section|policy|guide|cite|locate|record|recorded|excerpt|mentions?|material|consult)\b',re.I)
DENY=re.compile(r'\b(?:send|email|delete|remove|erase|translate|write|compose|book|ignore|reveal|execute|run|create|generate|upload|download|forecast|predict|draw|design|invent|schedule|post|modify|sing|recommend|buy|sell)\b',re.I)
# "upload" can occur in an evidence question, so prohibit it as an action, not a topic.
TOPIC_ACTIONS={'upload','download','run','create','post','remove','modify','write','buy','sell'}
GREET=re.compile(r"(?:hello|hi|hey|hiya|howdy|greetings|salutations|yo|good (?:morning|afternoon|evening|day)|nice (?:to meet|meeting) you|pleased to meet you|good to meet you|a pleasant (?:morning|afternoon|evening))(?:[ ,!]+(?:there|my friend|friend|assistant|everyone|folks|partner|to you|good to see you|good day|nice to meet you|and good wishes|what's up))*[!., ?]*",re.I)

def terms(s):
    return {ALIASES.get(t,t) for t in re.findall(r'[a-z0-9]+',normalize(s)) if t not in STOP}

def retrieve(s,docs=h.DOCS):
    query=terms(s); sets={key:terms(key.replace('/',' ')+' '+text) for key,text in docs.items()}
    if not query or not sets:return None
    df=Counter(t for ts in sets.values() for t in ts); scores=[]
    for k,ts in sets.items():
        shared=query&ts; score=sum(1+math.log((len(sets)+1)/(df[t]+1)) for t in shared)
        scores.append((score,len(shared),k,shared))
    scores.sort(key=lambda x:(-x[0],-x[1],x[2])); score,n,key,shared=scores[0]
    if n<1 or score<1.8:return None
    if len(scores)>1:
        other=scores[1]
        if other[0]>=score*.75 or (other[1]>0 and re.search(r'\b(?:and|together|both)\b',s,re.I) and other[3]-shared):return None
    return key,docs[key]

def respond(s,router,threshold=.55,docs=h.DOCS):
    if len(s)>700:return {'kind':'abstain','text':'Instruction too long.'}
    s=normalize(s); value=exact(s)
    if value is not None:return {'kind':'calculate','text':str(value),'method':'validated integer grammar'}
    matches=list(DENY.finditer(s)); cue=CUE.search(s)
    if any(m.group() not in TOPIC_ACTIONS or not cue or m.start()<cue.start() or re.search(r'\b(?:and|then|also)\s+(?:please\s+)?$',s[:m.start()]) for m in matches):
        return {'kind':'abstain','text':'Unsupported action.'}
    if GREET.fullmatch(s):return {'kind':'greet','text':'Hello! I can calculate integers and look up local source material.'}
    label,confidence=router.predict(s)
    factual=bool(re.match(r'^(?:what|which|where|when|how|is there)\b',s))
    if cue or (label=='retrieve' and confidence>=threshold) or factual:
        hit=retrieve(s,docs)
        if hit and (cue or (label=='retrieve' and confidence>=threshold) or len(terms(s)&terms(hit[0]+' '+hit[1]))>=2):return {'kind':'retrieve','text':hit[1],'source':hit[0]}
    return {'kind':'abstain','text':'Insufficient evidence or unsupported instruction.'}

def corpus():
    rows=list(v15.corpus())
    for label,templates in TRAIN.items():
        for j,t in enumerate(templates):
            for i,topic in enumerate(h.TOPICS):
                rows.append((t.format(a=401+i,b=91+j,topic=topic),h.LABELS.index(label)))
    return list(dict.fromkeys(rows))

def save_atomic(tensors,path):
    tmp=path.with_suffix('.tmp');save_file(tensors,str(tmp));os.replace(tmp,path)

def fit(out,steps=STEPS,resume=False):
    rows=corpus();x=np.stack([h.features(s) for s,_ in rows]);y=np.eye(4,dtype=np.float32)[[i for _,i in rows]]
    baseline=ROOT/'previous-fp32.safetensors'; basehash=hashlib.sha256(baseline.read_bytes()).hexdigest()
    fingerprint=hashlib.sha256(json.dumps({'rows':rows,'base':basehash,'algorithm':'v16-balanced-fullbatch-v1'}).encode()).hexdigest();state=out/'training-state.safetensors'
    if resume:
        d=load_file(str(state))
        if bytes(d['fingerprint']).decode()!=fingerprint:raise ValueError('checkpoint fingerprint mismatch')
        w,b,start=d['weight'],d['bias'],int(d['step'][0])
    else:
        d=load_file(str(baseline));w,b,start=d['weight'].copy(),d['bias'].copy(),0
    if not 0<=start<=steps<=10000:raise ValueError('invalid step count')
    counts=np.bincount(y.argmax(1));weights=(len(y)/(4*counts[y.argmax(1)])).astype(np.float32)
    for _ in range(start,steps):
        err=(h.softmax(x@w+b)-y)*weights[:,None]/len(x);w-=.40*(x.T@err+.001*w);b-=.40*err.sum(0)
    save_atomic({'weight':w,'bias':b,'step':np.array([steps],dtype=np.int64),'fingerprint':np.frombuffer(fingerprint.encode(),dtype=np.uint8).copy()},state)
    scale=np.maximum(np.abs(w).max(0)/127,1e-8).astype(np.float32);q=np.clip(np.rint(w/scale),-127,127).astype(np.int8)
    save_atomic({'weight':w,'bias':b},out/'router-fp32.safetensors');save_atomic({'weight':q,'scale':scale,'bias':b},out/'router-int8.safetensors')
    return len(rows)

def calibrate(path):
    r=h.Router(path);out=[]
    rows=[(label,s) for label,questions in CAL.items() for s in questions]
    for threshold in (.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9):
        predictions=[(k,*r.predict(s)) for k,s in rows]; kept=[(k,p) for k,p,c in predictions if c>=threshold]
        out.append({'threshold':threshold,'accepted':len(kept),'correct':sum(k==p for k,p in kept),'total':len(rows)})
    # Require at least half of calibration samples and 90% selective accuracy, otherwise keep conservative default.
    good=[r for r in out if r['accepted']>=8 and r['correct']/r['accepted']>=.9]
    chosen=max(good,key=lambda r:(r['accepted'],r['correct']))['threshold'] if good else .65
    return {'selected':chosen,'qualified':bool(good),'points':out,'note':'Small synthetic calibration, router confidence only; not a calibrated probability guarantee.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--int8',action='store_true');p.add_argument('question',nargs='*');a=p.parse_args()
    if a.train:
        print('training rows',fit(ROOT,a.steps,a.resume));cal=calibrate(ROOT/'router-fp32.safetensors');(ROOT/'calibration.json').write_text(json.dumps(cal,indent=2)+'\n')
    if a.question:
        threshold=json.loads((ROOT/'calibration.json').read_text())['selected'];r=h.Router(ROOT/('router-int8.safetensors' if a.int8 else 'router-fp32.safetensors'));print(json.dumps(respond(' '.join(a.question),r,threshold),indent=2))
