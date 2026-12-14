"""Hierarchical byte BPE, synthetic-only fitting. No external model dependency."""
import collections,hashlib,json,heapq
def require(c,m):
    if not c:raise ValueError(m)
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def fixture54():
    rows=[]
    # Exact synthetic engineering fixtures, intentionally non-natural-language.
    for i in range(64):
        split='train' if i<48 else 'smoke_validation'
        p=' '.join(f'unit-{(i+j)%19:02d}: alpha beta gamma delta' for j in range(2+i%9))
        a=' '.join(f'result-{(i+j)%23:02d}: alpha beta' for j in range(1+i%5))
        rows.append({'id':f'F54S{i:03d}','split':split,'prompt':p,'answer':a})
    return rows
class Hierarchical:
    def __init__(self,merges=()):
        require(len(merges)<=763,'merge cap')
        self.merges=[];self.expansions={5+i:bytes([i]) for i in range(256)};seen=set()
        for i,p in enumerate(merges):
            require(isinstance(p,(list,tuple)) and len(p)==2 and all(type(k)==int and k in self.expansions for k in p),'invalid merge dependency')
            p=tuple(p);require(p not in seen,'duplicate merge')
            b=self.expansions[p[0]]+self.expansions[p[1]]
            require(len(b)<=128,'expansion too long')
            self.expansions[261+i]=b;self.merges.append(p);seen.add(p)
        self.rank={p:i for i,p in enumerate(self.merges)};self.vocab=261+len(self.merges)
    @staticmethod
    def apply(seq,p,k):
        out=[];i=0
        while i<len(seq):
            if i+1<len(seq) and (seq[i],seq[i+1])==p:out.append(k);i+=2
            else:out.append(seq[i]);i+=1
        return out
    @classmethod
    def fit(cls,rows,limit=763):
        require(rows==[r for r in fixture54() if r['split']=='train'],'only exact F54 synthetic training fixtures allowed')
        require(type(limit)==int and 0<=limit<=763,'merge limit')
        seqs=[[5+b for b in r[k].encode()] for r in rows for k in ('prompt','answer')]
        merges=[];exp={5+i:bytes([i]) for i in range(256)}
        for k in range(261,261+limit):
            counts=collections.Counter(p for s in seqs for p in zip(s,s[1:]) if len(exp[p[0]])+len(exp[p[1]])<=128)
            if not counts:break
            p,n=min(counts.items(),key=lambda x:(-x[1],x[0]))
            if n<2:break
            merges.append(p);exp[k]=exp[p[0]]+exp[p[1]]
            seqs=[cls.apply(s,p,k) for s in seqs]
        return cls(merges)
    def encode(self,s):
        require(isinstance(s,str),'text required')
        ids=[5+b for b in s.encode()];n=len(ids)
        if n<2:return ids
        left=[i-1 for i in range(n)];right=[i+1 for i in range(n)];right[-1]=-1
        heap=[]
        def offer(i):
            if i<0:return
            j=right[i]
            if j<0:return
            rank=self.rank.get((ids[i],ids[j]))
            if rank is not None:heapq.heappush(heap,(rank,i,j))
        for i in range(n-1):offer(i)
        while heap:
            rank,i,j=heapq.heappop(heap)
            if ids[i]<0 or ids[j]<0 or right[i]!=j or self.rank.get((ids[i],ids[j]))!=rank:continue
            ids[i]=261+rank;ids[j]=-1;k=right[j];right[i]=k
            if k>=0:left[k]=i
            offer(left[i]);offer(i)
        return [k for k in ids if k>=0]
    def decode(self,ids,errors='strict'):
        require(all(type(k)==int and k in self.expansions for k in ids),'invalid or structural token')
        return b''.join(self.expansions[k] for k in ids).decode('utf-8',errors)
    def manifest(self):
        return {'type':'flash-hierarchical-byte-v1','vocab':self.vocab,'merges':[list(p) for p in self.merges],'fit_scope':'F54 exact synthetic train only'}
    @classmethod
    def restore(cls,m):
        t=cls(m['merges']);require(t.manifest()==m,'manifest mismatch');return t
