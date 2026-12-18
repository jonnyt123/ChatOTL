"""Learn a neural residual over frozen F79 sentence-pair representations."""
from functools import lru_cache
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from evaluate80 import WEIGHTS,net
from model import require
import pairs69 as p

EXTRA = 6


@lru_cache(maxsize=65536)
def grams(token):
    text = '^'+token+'$'
    return frozenset(zip(text,text[1:]))


def affinity(token,other):
    a = grams(token)
    values = []
    for j,w in enumerate(other):
        b = grams(w)
        sim = 2*len(a&b)/(len(a)+len(b))
        values.append((sim,j))
    values.sort(reverse=True)
    top,j = values[0]
    second = values[1][0] if len(values)>1 else 0.
    mate = other[j]
    return (top,second,top-second,j/max(1,len(other)-1),float(token[0]==mate[0]),
            abs(len(token)-len(mate))/max(len(token),len(mate)))


def inputs(rows):
    ids,flags,align = net.batch(rows,True)[0]
    sides = []
    for r in rows:
        a,b = [p.words(r[key]) for key in ('a','b')]
        for left,right in ((a,b),(b,a)):
            sides.append([affinity(w,right) for w in left]+[(0.,)*EXTRA]*(ids.size(1)-len(left)))
    return (ids,flags,align),torch.cat((flags,torch.tensor(sides,dtype=flags.dtype)),dim=-1)


def frozen(root,seed):
    path = Path(root)/('context_control_'+seed)/'weights.safetensors'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==WEIGHTS[seed],'frozen fingerprint')
    model = net.BindingNet().requires_grad_(False).eval()
    model.load_state_dict(load_file(str(path)),strict=True)
    return model


@torch.no_grad()
def encode(model,rows):
    x,features = inputs(rows)
    hidden = []
    handle = model.shared.register_forward_hook(lambda m,inp,z:hidden.append(z))
    try:
        logp,_,tags = model(*x)
    finally:
        handle.remove()
    return logp,hidden[0],torch.cat((features,tags.softmax(-1)),dim=-1),x[0].ne(0)


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(p.DIM+EXTRA+4,32,3,padding=1)
        self.context = nn.Conv1d(32,32,3,padding=1)
        self.project = nn.Linear(96,32)
        self.norm = nn.LayerNorm(160)
        self.mix = nn.Linear(160,64)
        self.output = nn.Linear(64,3)
        self.gain = nn.Parameter(torch.tensor([.5]))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,logp,z,features,mask):
        valid = mask.unsqueeze(-1)
        h = F.gelu(self.conv((features*valid).transpose(1,2)))
        h = F.gelu(self.context(h*mask.unsqueeze(1))).transpose(1,2)
        avg = (h*valid).sum(1)/valid.sum(1)
        peak = h.masked_fill(~valid,-1e4).amax(1)
        joint = torch.cat((avg,peak),1).reshape(len(z),128)
        representation = self.norm(torch.cat((joint,F.gelu(self.project(z))),1))
        delta = self.output(F.gelu(self.mix(representation)))
        return F.log_softmax(logp+self.gain*delta,dim=1)
