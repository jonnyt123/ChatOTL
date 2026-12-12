"""Build a separate, bounded from-scratch experiment, not a continuation corpus."""
import argparse,hashlib,json,pathlib,struct,subprocess
from prepare import acquire,segments,words,EXCLUDED,REVISION
def build(directory,audit,cutoff):
    directory.mkdir(parents=True,exist_ok=False)
    vocab={};valid=set();counts={};texts={}
    for split in ('valid','train'):
        source=acquire(split,directory)
        seen=set();count=0
        with (directory/f'{split}.bin').open('xb') as out,(directory/f'{split}.jsonl').open('x') as text:
            for i,raw in segments(source):
                if split=='train' and i>cutoff:break
                if not raw.strip():continue
                s=raw.decode('utf-8')
                w=words(s)
                if not w or (split=='train' and i==EXCLUDED):continue
                digest=hashlib.sha256(' '.join(w).encode()).digest()
                if digest in seen or (split=='train' and digest in valid):continue
                seen.add(digest);count+=1
                ids=[vocab.setdefault(x,len(vocab)+1) for x in w]
                out.write(struct.pack('<II',i,len(ids)));out.write(struct.pack(f'<{len(ids)}I',*ids))
                if split=='train' or i<1024:
                    text.write(json.dumps({'id':i,'text':'\n'.join(l.strip() for l in s.splitlines() if l.strip())},ensure_ascii=False)+'\n')
        counts[split]=count
        if split=='valid':valid=seen
    assert counts['valid']==27630 and counts['train']>4000
    result=subprocess.run([audit,str(directory/'valid.bin'),str(directory/'train.bin'),str(cutoff),str(directory/'train-reject.tsv'),str(counts['train']),str(directory/'valid-reject.tsv')],capture_output=True,text=True,check=True)
    print(result.stdout,flush=True)
    report=json.loads(next(l[13:] for l in result.stdout.splitlines() if l.startswith('AUDIT_RESULT ')))
    for split in ('train','valid'):
        reject={int(l.split()[0]) for l in (directory/f'{split}-reject.tsv').read_text().splitlines()}
        rows=[json.loads(l) for l in (directory/f'{split}.jsonl').read_text().splitlines()]
        retained=[r for r in rows if r['id'] not in reject]
        assert len(retained)>=(4000 if split=='train' else 512)
        with (directory/f'{split}-qualified.jsonl').open('x') as f:
            for r in retained:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        texts[split]={'documents':len(retained),'rejected_total':len(reject),'sha256':hashlib.sha256((directory/f'{split}-qualified.jsonl').read_bytes()).hexdigest()}
    assert texts['train']['documents']==counts['train']-report['prefix_rejected']
    m={'scope':'isolated fresh-initialization control only; no historical checkpoint or corpus admission','source':'roneneldan/TinyStories','revision':REVISION,'license':'CDLA-Sharing-1.0','license_url':'https://cdla.dev/sharing-1-0/','cutoff':cutoff,'corpus':texts,'audit':report,'historical_corpus_checked':False,'continuation_admitted_tokens':0}
    (directory/'qualification.json').write_text(json.dumps(m,indent=2))
    print('CONTROL_QUALIFICATION',json.dumps(m),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=pathlib.Path);p.add_argument('audit');p.add_argument('--cutoff',type=int,default=6000);a=p.parse_args();build(a.directory,a.audit,a.cutoff)
