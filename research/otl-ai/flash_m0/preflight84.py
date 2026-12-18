"""Read-only data and runtime qualification before F84 allocation."""
import json
import sys
from pathlib import Path

import corpus84 as d

if __name__=='__main__':
    root,cache,out = map(Path,sys.argv[1:])
    train,synthetic,panels,manifest = d.load(root,cache)
    for k,rows in panels.items():
        print('F84_PANEL',k,len(rows),sum(map(d.overlap,rows)),flush=True)
    print('F84_TRAIN',len(train),len(synthetic),flush=True)
    (out/'manifest.json').write_bytes(d.c.canonical(manifest))
