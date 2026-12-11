"""Offline-first, append-only corpus index; no downloads or paid APIs."""
import argparse, collections, hashlib, json, re, sqlite3, unicodedata
from pathlib import Path

LICENSES = {'CDLA-Sharing-1.0', 'CC0-1.0', 'CC-BY-4.0', 'CC-BY-SA-4.0', 'Public-Domain'}

def sha(b): return hashlib.sha256(b).hexdigest()
def words(text): return re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())
def shingles(w): return {' '.join(w[i:i+5]) for i in range(max(1, len(w)-4))}
def fingerprint(s):
    v = [0]*64
    for item in s:
        h = int.from_bytes(hashlib.blake2b(item.encode(), digest_size=8).digest(), 'big')
        for i in range(64): v[i] += 1 if h >> i & 1 else -1
    return sum(1<<i for i,n in enumerate(v) if n>=0)

class Corpus:
    def __init__(self, path):
        self.db=sqlite3.connect(path)
        self.db.executescript('''PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, split TEXT NOT NULL, source TEXT NOT NULL, body TEXT NOT NULL, provenance TEXT NOT NULL, word_count INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS bands(band INTEGER NOT NULL, value INTEGER NOT NULL, id TEXT NOT NULL REFERENCES docs(id), PRIMARY KEY(band,value,id));
        CREATE TABLE IF NOT EXISTS rejected(id TEXT, split TEXT, source TEXT, reason TEXT, duplicate_of TEXT);
        ''')
    def add(self, d):
        for k in ('text','source','url','license','rights_evidence','upstream_id','revision','split'):
            if not isinstance(d.get(k),str) or not d[k].strip(): raise ValueError('missing '+k)
        if d['license'] not in LICENSES or d['split'] not in ('train','validation','test'): raise ValueError('unapproved license or split')
        if not d['url'].startswith('https://') or not d['rights_evidence'].startswith('https://'): raise ValueError('HTTPS provenance required')
        if d['license']=='Public-Domain' and not d.get('jurisdiction_review'): raise ValueError('public-domain jurisdiction review required')
        w=words(d['text']); key=sha(' '.join(w).encode()); s=shingles(w); f=fingerprint(s)
        if len(w)<20: raise ValueError('document too short')
        with self.db:
            # Holdouts must be indexed before training; no late split leakage.
            if d['split']!='train' and self.db.execute("SELECT 1 FROM docs WHERE split='train' LIMIT 1").fetchone(): raise ValueError('index all holdouts before training')
            hit=self.db.execute('SELECT id FROM docs WHERE id=?',(key,)).fetchone()
            reason='exact'
            bands=[(i,(f>>(16*i))&65535) for i in range(4)]
            if not hit:
                reason='near'
                candidates=set()
                for i,b in bands:
                    candidates.update(row[0] for row in self.db.execute('SELECT id FROM bands WHERE band=? AND value=?',(i,b)))
                for other in sorted(candidates):
                    t=shingles(words(self.db.execute('SELECT body FROM docs WHERE id=?',(other,)).fetchone()[0]))
                    if len(s&t)/len(s|t)>=.8: hit=(other,); break
            if hit:
                self.db.execute('INSERT INTO rejected VALUES(?,?,?,?,?)',(key,d['split'],d['source'],reason,hit[0])); return False
            provenance=json.dumps({k:v for k,v in d.items() if k!='text'},sort_keys=True)
            self.db.execute('INSERT INTO docs VALUES(?,?,?,?,?,?)',(key,d['split'],d['source'],d['text'],provenance,len(w)))
            self.db.executemany('INSERT INTO bands VALUES(?,?,?)',[(i,b,key) for i,b in bands]); return True
    def manifest(self):
        return {'count_unit':'normalized words, NOT training tokens','groups':[dict(zip(('split','source','documents','words'),row)) for row in self.db.execute('SELECT split,source,count(*),sum(word_count) FROM docs GROUP BY split,source ORDER BY split,source')], 'rejections':dict(self.db.execute('SELECT reason,count(*) FROM rejected GROUP BY reason')),'near_duplicate_method':'64-bit shingle SimHash, four bands, candidate Jaccard >= 0.8; approximate recall'}
    def balanced(self, seed=0):
        """Round robin source groups, one appearance per document, deterministic."""
        import random
        rng=random.Random(seed)
        groups=collections.defaultdict(list)
        for source,key in self.db.execute("SELECT source,id FROM docs WHERE split='train' ORDER BY source,id"): groups[source].append(key)
        for g in groups.values(): rng.shuffle(g)
        while groups:
            for source in sorted(list(groups)):
                key=groups[source].pop(); yield key,self.db.execute('SELECT body FROM docs WHERE id=?',(key,)).fetchone()[0]
                if not groups[source]: del groups[source]

def main():
    p=argparse.ArgumentParser(); p.add_argument('db'); p.add_argument('jsonl',nargs='+'); a=p.parse_args(); c=Corpus(a.db)
    for path in a.jsonl:
        with open(path,encoding='utf-8') as stream:
            for line in stream:
                if line.strip(): c.add(json.loads(line))
    print(json.dumps(c.manifest(),indent=2))
if __name__=='__main__': main()
