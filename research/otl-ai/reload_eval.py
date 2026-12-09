"""Reload exported checkpoints and score held-out and disjoint synthetic probes."""
import json, torch
from pathlib import Path
from safetensors.torch import load_file
import experiment_v3 as e
import nano_v2 as n

def main():
    torch.set_num_threads(1)
    p=Path('larger-v3'); tok=e.Tokenizer(json.loads((p/'tokenizer.json').read_text())); _,te,ood=e.datasets(); report={}
    for file in ['model.safetensors','model-int8.safetensors']:
        raw=load_file(str(p/file)); m=e.Model(tok); m.load_state_dict({k:v.float()*raw[k+'.scale'] if k+'.scale' in raw else v for k,v in raw.items() if not k.endswith('.scale')}); report[file]={'heldout':e.score(m,te,tok),'external':e.score(m,ood,tok)}
    q=Path('resumed-v2'); m=n.load(q/'nano-v2.safetensors',dict(width=64,layers=2,context=64)); report['resumed_external']=n.benchmark(m,ood)
    Path('reload-evaluation.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
