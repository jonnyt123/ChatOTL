"""Prepare locally generated, provenance-tagged instructions for offline LoRA."""
import argparse, json
from pathlib import Path
from nano_v2 import corpus, split

def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in zip(('train','eval'),split(corpus())):
        with (out/(name+'.jsonl')).open('w',encoding='utf8') as f:
            for r in rows:
                record={**r,'text':f"User: {r['prompt']}\nAssistant: {r['answer']}"}
                f.write(json.dumps(record)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); prepare(p.parse_args().out)
