"""Foundation12: pinned, streaming source materialization. Never admits records."""
import argparse, hashlib, json, os, pathlib, re, struct, tempfile, unicodedata, urllib.request
REVISION='f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
SPECS={'valid':(22502601,'6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d'),
       'train':(2227753162,'6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443')}
MARKER=b'<|endoftext|>'
WORDS=re.compile(r"[^\W_]+(?:'[^\W_]+)*")
EXCLUDED=569570

def words(s):
    return WORDS.findall(unicodedata.normalize('NFKC',s).lower().replace('’',"'"))

def acquire(split, directory):
    length,digest=SPECS[split]
    dst=directory/f'{split}.txt'
    if dst.exists():
        with dst.open('rb') as f:
            assert dst.stat().st_size==length and hashlib.file_digest(f,'sha256').hexdigest()==digest
        return dst
    tmp=dst.with_suffix('.partial')
    h=hashlib.sha256();n=0
    try:
        url=f'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/TinyStoriesV2-GPT4-{split}.txt'
        with urllib.request.urlopen(url,timeout=60) as src,tmp.open('xb') as out:
            for block in iter(lambda:src.read(1024*1024),b''):
                n+=len(block)
                if n>length:raise ValueError('size overflow')
                h.update(block);out.write(block)
            out.flush();os.fsync(out.fileno())
        if (n,h.hexdigest())!=(length,digest):raise ValueError('source digest mismatch')
        os.link(tmp,dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst

def segments(src, chunk=1024*1024):
    pending=b'';i=0
    with src.open('rb') as f:
        for block in iter(lambda:f.read(chunk),b''):
            parts=(pending+block).split(MARKER);pending=parts.pop()
            if len(pending)>2*1024*1024:raise ValueError('oversized document')
            for part in parts:
                yield i,part;i+=1
        yield i,pending

def prepare(directory):
    directory.mkdir(parents=True,exist_ok=True)
    vocab={};valid=set();reports={}
    for split in ('valid','train'):
        src=acquire(split,directory)
        dst=directory/f'{split}.bin'
        tmp=dst.with_suffix('.bin.partial')
        if dst.exists() or tmp.exists():raise FileExistsError(dst)
        seen=set();stats=dict(raw_segments=0,empty=0,normalized_empty=0,duplicates=0,cross=0,excluded=0,documents=0,words=0)
        try:
            with tmp.open('xb') as out:
                for i,part in segments(src):
                    stats['raw_segments']+=1
                    if not part.strip():stats['empty']+=1;continue
                    w=words(part.decode('utf-8'))
                    if not w:stats['normalized_empty']+=1;continue
                    if split=='train' and i==EXCLUDED:stats['excluded']+=1;continue
                    digest=hashlib.sha256(' '.join(w).encode()).digest()
                    if split=='train' and digest in valid:stats['cross']+=1;continue
                    if digest in seen:stats['duplicates']+=1;continue
                    seen.add(digest)
                    ids=[vocab.setdefault(x,len(vocab)+1) for x in w]
                    out.write(struct.pack('<II',i,len(ids)));out.write(struct.pack(f'<{len(ids)}I',*ids))
                    stats['documents']+=1;stats['words']+=len(ids)
                out.flush();os.fsync(out.fileno())
            expected=(27630,4409699) if split=='valid' else (2717493,436580493)
            assert (stats['documents'],stats['words'])==expected,stats
            os.link(tmp,dst)
        finally:tmp.unlink(missing_ok=True)
        if split=='valid':valid=seen
        reports[split]=stats
    print('PREPARED',json.dumps({'splits':reports,'word_types':len(vocab),'status':'quarantine','admitted_training_tokens':0}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=pathlib.Path);a=p.parse_args();prepare(a.directory)
