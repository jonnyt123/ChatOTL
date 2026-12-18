"""Read-only F82 prediction cache for the disjoint F83 benchmark."""
from pathlib import Path
import json
import sys
import torch

from learn82 import features, augment, split
from replay81 import setup, predict, check, load_file
from symmetry82 import symmetric
from role82 import Encoder
import panel82
import panel83


@torch.inference_mode()
def run(folder, root, dest):
    setup('portable')
    panel83.verify()
    tests = panel83.panels()
    train, _ = panel82.fit()
    state = json.loads((folder/'encoder.json').read_bytes())
    keys, take, x = features(train, tests, Encoder(state))
    n = len(train)
    report = dict(optimizer_updates=0, additional_fits=0, promotion=False,
                  panels={k: panel82.old.digest(v) for k,v in tests.items()}, predictions={})
    for name in ('role','flash_a','flash_b'):
        z = x if name=='role' else augment(root,name[-1],keys,x,n)
        saved = load_file(str(folder/(name+'.safetensors')))
        check(torch.equal(saved['train'],z[:n]),'training parity')
        scores = predict(saved,symmetric(z[n:]))[take]
        check(torch.isfinite(scores).all(),'finite')
        votes = (scores-scores[:,:,1:2]).amax(1).argmax(1).tolist()
        report['predictions'][name] = split(votes,tests)
        print('F83_FROZEN',name,len(votes),flush=True)
    dest.write_text(json.dumps(report,allow_nan=False)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
