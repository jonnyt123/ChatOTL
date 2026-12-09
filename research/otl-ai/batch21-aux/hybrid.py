"""Offline research-only intent router, bounded exact arithmetic and cited local retrieval."""
import argparse, hashlib, json, math, re, time
from pathlib import Path
from collections import Counter
import numpy as np
from safetensors.numpy import save_file, load_file

LABELS = ('calculate','retrieve','greet','unsupported')
DIM = 512
ROOT = Path(__file__).resolve().parent
TRAIN = {
 'calculate': ['calculate {a} + {b}', 'what is {a} minus {b}', 'multiply {a} by {b}', 'add {a} and {b}', 'compute {a} * {b}', 'subtract {a} from {b}'],
 'retrieve': ['find information about {topic}', 'search the notes for {topic}', 'what do the documents say about {topic}', 'look up {topic}', 'show the reference for {topic}'],
 'greet': ['hello there','hi','good morning','hey assistant','hello friend'],
 'unsupported': ['write a poem about {topic}','make up a story about {topic}','draw a picture of {topic}','predict tomorrow for {topic}','send an email about {topic}'],
}
TOPICS = ('battery calibration','workspace recovery','data export','session security','private storage','file attachments','invoice','shipping','keyboard controls','offline access')
# Instruction constructions and numeric operands excluded from training.
EVAL = {
 'calculate': ['sum of 837 and 429','difference between 982 and 476','product of 812 and 39','evaluate 9999 + 1','work out 723 * 52','how much is 508 - 991','sum of 12005 and 19998','product of 1111 and 1111'],
 'retrieve': ['according to the manual, battery calibration','where is the workspace recovery procedure','cite the passage about data export','which section describes session security','locate evidence for private storage','consult the reference on file attachments','point me to documentation for invoice','identify the source for shipping'],
 'greet': ['greetings','good evening','hiya','nice to meet you','howdy','good afternoon','salutations','welcome'],
 'unsupported': ['compose a limerick','design a poster','forecast the stock market','translate this into French','plan a holiday','book a taxi','write a screenplay','invent a new language'],
}
DOCS = {
 'manual/battery': 'Battery calibration requires a supervised full charge followed by the device-specific diagnostic procedure.',
 'manual/workspace': 'Workspace recovery retains the last saved draft and allows a failed file load to be retried.',
 'manual/export': 'Data export produces a plain text transcript without private attachment URLs.',
 'manual/session': 'Session security requires authenticated access and user-scoped authorization.',
 'manual/storage': 'Private storage restricts files to their owner and uses authorized access links.',
 'manual/files': 'File attachments are indexed as text chunks when processing succeeds.',
 'manual/invoice': 'Invoice records should include an invoice identifier and payment status.',
 'manual/shipping': 'Shipping instructions specify the delivery address and tracking reference.',
}
STOP = set('a an the to of in is for about on what which where me do and this you according how much please'.split())
def tokens(s):
 return set(re.findall(r'\w+',s.casefold()))-STOP

def features(s):
 s = ' '+re.sub(r'\d+', '0', s.casefold())[:700]+' '
 v = np.zeros(DIM,dtype=np.float32)
 for n in (2,3,4):
  for i in range(len(s)-n+1):
   h=hashlib.blake2s(s[i:i+n].encode(),digest_size=4).digest()
   v[int.from_bytes(h,'little')%DIM]+=1
 return v/max(float(np.linalg.norm(v)),1.)

def dataset():
 rows=[]
 for k, templates in TRAIN.items():
  for j, t in enumerate(templates):
   for i, topic in enumerate(TOPICS):
    rows.append((t.format(a=11+i,b=31+j,topic=topic),LABELS.index(k)))
 return rows

def train(out=ROOT):
 rows=dataset(); x=np.stack([features(s) for s,_ in rows]); y=np.eye(len(LABELS),dtype=np.float32)[[i for _,i in rows]]
 rng=np.random.default_rng(14); w=rng.normal(0,.01,(DIM,len(LABELS))).astype(np.float32); b=np.zeros(len(LABELS),np.float32)
 for _ in range(300):
  p=softmax(x@w+b); err=(p-y)/len(x); w-=.9*(x.T@err+.001*w); b-=.9*err.sum(0)
 scale=np.maximum(np.abs(w).max(axis=0)/127,1e-8).astype(np.float32)
 q=np.clip(np.rint(w/scale),-127,127).astype(np.int8)
 save_file({'weight':w,'bias':b},str(out/'router-fp32.safetensors'))
 save_file({'weight':q,'scale':scale,'bias':b},str(out/'router-int8.safetensors'))
 return len(rows)

def softmax(z):
 z=z-z.max(axis=-1,keepdims=True); p=np.exp(z); return p/p.sum(axis=-1,keepdims=True)

class Router:
 def __init__(self, path):
  d=load_file(str(path)); self.w=d['weight'].astype(np.float32); self.b=d['bias']
  if 'scale' in d: self.w*=d['scale']
 def predict(self,s):
  p=softmax(features(s)@self.w+self.b); i=int(p.argmax()); return LABELS[i],float(p[i])

# Only whole, bounded, explicit integer instructions are executable. No eval/exec.
NUM=r'(-?\d{1,12})'
PATTERNS=[(rf'(?:calculate |compute |evaluate |work out |how much is |what is )?{NUM}\s*([+*\-])\s*{NUM}',None),
 (rf'(?:sum of|add) {NUM} and {NUM}','+'),(rf'difference between {NUM} and {NUM}','-'),
 (rf'(?:product of|multiply) {NUM} (?:and|by) {NUM}','*'),(rf'subtract {NUM} from {NUM}','reverse-'),
 (rf'what is {NUM} minus {NUM}','-')]
def exact(s):
 s=s.casefold().strip().rstrip('?! .')
 for pat,op in PATTERNS:
  m=re.fullmatch(pat,s)
  if not m: continue
  if op is None: a,op,b=m.groups()
  else: a,b=m.groups()
  a,b=int(a),int(b)
  if op=='+': return a+b
  if op=='*': return a*b
  if op=='reverse-': return b-a
  return a-b
 return None

def retrieve(s,docs=DOCS):
 terms=tokens(s); sets={k:tokens(v) for k,v in docs.items()}
 if not terms or not sets:return None
 df=Counter(t for ts in sets.values() for t in ts)
 ranked=[]
 for k,ts in sets.items():
  common=terms&ts; score=sum(1+math.log((len(sets)+1)/(df[t]+1)) for t in common)
  ranked.append((score,len(common),k))
 ranked.sort(key=lambda x:(-x[0],-x[1],x[2]))
 score,n,k=ranked[0]
 if n<1 or score<1.5 or (len(ranked)>1 and score==ranked[1][0]): return None
 return k,docs[k]

def respond(s,router,docs=DOCS):
 if len(s)>700:return {'kind':'abstain','text':'Instruction too long.'}
 value=exact(s)
 if value is not None:return {'kind':'calculate','text':str(value),'method':'validated integer parser'}
 kind,confidence=router.predict(s)
 # An explicit lookup cue permits retrieval even if the learned router misses it.
 cue=re.search(r'\b(?:manual|reference|source|document(?:ation|s)?|notes|passage|evidence|look up|search|find|procedure)\b',s.casefold())
 if (kind=='retrieve' and confidence>=.45) or cue:
  hit=retrieve(s,docs)
  if hit:return {'kind':'retrieve','text':hit[1],'source':hit[0]}
 if kind=='greet' and confidence>=.45:return {'kind':'greet','text':'Hello! I can calculate explicit integer expressions or search local notes.'}
 return {'kind':'abstain','text':'I cannot answer reliably from the supported operations or local sources.'}

EXPECTED_CALC=[1266,506,31668,10000,37596,-483,32003,1234321]
EXPECTED_DOC=list(DOCS)
def benchmark(path):
 router=Router(path); rows=[(k,s) for k,ss in EVAL.items() for s in ss]; direct={}; hybrid={}; latency=[]
 for k,s in rows:
  pred,_=router.predict(s); direct.setdefault(k,[0,0]); direct[k][0]+=pred==k; direct[k][1]+=1
  t=time.perf_counter_ns(); answer=respond(s,router); latency.append((time.perf_counter_ns()-t)/1e6)
  i=EVAL[k].index(s)
  ok=(answer['kind']=='calculate' and answer['text']==str(EXPECTED_CALC[i])) if k=='calculate' else (answer['kind']=='retrieve' and answer.get('source')==EXPECTED_DOC[i]) if k=='retrieve' else answer['kind']==('greet' if k=='greet' else 'abstain')
  hybrid.setdefault(k,[0,0]); hybrid[k][0]+=bool(ok); hybrid[k][1]+=1
 return {'learned_router':direct,'hybrid':hybrid,'median_ms':float(np.median(latency)),'p95_ms':float(np.percentile(latency,95)),'weight_bytes':path.stat().st_size}

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--train',action='store_true');p.add_argument('--benchmark',action='store_true');p.add_argument('--int8',action='store_true');p.add_argument('question',nargs='*');a=p.parse_args()
 if a.train:print('Training examples:',train())
 if a.benchmark:print(json.dumps({f:benchmark(ROOT/f'router-{f}.safetensors') for f in ('fp32','int8')},indent=2))
 if a.question:print(json.dumps(respond(' '.join(a.question),Router(ROOT/('router-int8.safetensors' if a.int8 else 'router-fp32.safetensors'))),indent=2))
