"""Read-only training-pool predictions; evaluation examples never enter the sampler."""
import json
from pathlib import Path
import sys
import torch
from neural84 import encode,frozen
from train87 import init as old_init,setup
from train94 import init
from score84 import digits
import plan94 as d


@torch.no_grad()
def mine(root,cache,parent,earlier):
    setup('portable')
    natural,_,info=d.prior(root,cache)
    if d.hash_rows(info)!=d.PARENT:raise ValueError('parent manifest')
    result={}
    for seed in d.SEEDS:
        backbone=frozen(root,seed)
        heads=[old_init(seed,earlier)[0].eval(),init(seed,parent)[0].eval()]
        p=[[],[]]
        fit=natural[12000:20400]
        for i in range(0,len(fit),48):
            x=encode(backbone,fit[i:i+48])
            for j,h in enumerate(heads):
                p[j].extend(h(*x).argmax(1).tolist())
        result[seed]=dict(old=digits(p[0]),recent=digits(p[1]),summary=d.mining_summary(natural,*p))
    return result


if __name__=='__main__':
    root,cache,parent,earlier,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps(mine(root,cache,parent,earlier),sort_keys=True,separators=(',',':')))
