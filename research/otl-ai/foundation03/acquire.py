"""Pinned, bounded TinyStories streaming export; no hosted compute or paid inference."""
import argparse, json, os
from pathlib import Path

REPO='roneneldan/TinyStories'
REVISION='f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
URL=f'https://huggingface.co/datasets/{REPO}/tree/{REVISION}'

def export(rows, split, limit, output):
    if split not in ('train','validation') or limit<1: raise ValueError('invalid split or limit')
    output=Path(output); tmp=output.with_name(output.name+'.partial')
    if output.exists(): raise FileExistsError(output)
    count=0
    with tmp.open('x',encoding='utf-8') as f:
        try:
            from itertools import islice
            for i,row in enumerate(islice(rows,limit)):
                text=row.get('text')
                if not isinstance(text,str) or not text.strip(): raise ValueError(f'empty story at row {i}')
                d=dict(text=text,source='tinystories',url=URL,license='CDLA-Sharing-1.0',rights_evidence=f'https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md',upstream_id=f'{split}:{i}',revision=REVISION,split=split,synthetic=True)
                f.write(json.dumps(d,ensure_ascii=False)+'\n');count+=1
            if not count: raise ValueError('no stories exported')
            f.flush();os.fsync(f.fileno());os.link(tmp,output)
        finally: tmp.unlink(missing_ok=True)
    return count

def main():
    p=argparse.ArgumentParser();p.add_argument('split',choices=['train','validation']);p.add_argument('output');p.add_argument('--limit',type=int,required=True);a=p.parse_args()
    if a.limit<1: p.error('--limit must be positive')
    from datasets import load_dataset
    rows=load_dataset(REPO,revision=REVISION,split=a.split,streaming=True,token=False)
    print(json.dumps({'source':REPO,'revision':REVISION,'split':a.split,'exported':export(rows,a.split,a.limit,a.output)}))
if __name__=='__main__': main()
