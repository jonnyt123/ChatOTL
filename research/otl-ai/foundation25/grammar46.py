"""Research-only closed grammar for unsigned decimal addition/subtraction.
Full-input matching, bounded ASCII input, no fallback or execution of user code.
The learned digit model supplies numerical transitions. Not general NL parsing.
"""
import re, json, hashlib, pathlib, sys
import torch
from safetensors.torch import load_file
from digit35 import Digit,predict,equal
NUM=r'([0-9]{1,65})'
# Public interface defined independently of archived evaluation wording.
RULES=[(0,False,NUM+r'\s*\+\s*'+NUM),(1,False,NUM+r'\s*-\s*'+NUM),
       (0,False,NUM+r' plus '+NUM),(1,False,NUM+r' minus '+NUM),
       (0,False,r'add '+NUM+r' (?:and|to) '+NUM),
       (1,True,r'subtract '+NUM+r' from '+NUM),
       (0,False,r'(?:the )?sum of '+NUM+r' and '+NUM),
       (1,False,r'(?:the )?difference of '+NUM+r' and '+NUM),
       (0,False,r'increase '+NUM+r' by '+NUM),
       (1,False,r'decrease '+NUM+r' by '+NUM)]
PREFIX=r'(?:(?:please )?(?:calculate|compute|evaluate|what is|find) |please )?'
COMPILED=[(op,rev,re.compile(PREFIX+rule+r'[?.]?\Z',re.ASCII)) for op,rev,rule in RULES]
def parse(s):
    if not isinstance(s,str) or len(s)>256 or not s.isascii() or any(ord(c)<32 or ord(c)>126 for c in s):return None
    s=' '.join(s.lower().split())
    for op,rev,p in COMPILED:
        m=p.fullmatch(s)
        if m:
            a,b=map(int,m.groups());a,b=(b,a) if rev else (a,b)
            return (op,a,b) if op==0 or a>=b else None
    return None

def assess(core,rr):
    parsed=[parse(r['prompt']) for r in rr];pred=iter(predict(core,[v for v in parsed if v is not None]));cases=[]
    for r,v in zip(rr,parsed):
        p=next(pred) if v is not None else None
        cases.append(dict(prompt=r['prompt'],label=r['label'],expected=r['expected'],prediction=p,accepted=v is not None,exact=p==r['expected']))
    pos=[r for r in cases if r['label']];neg=[r for r in cases if not r['label']]
    return dict(total=len(cases),supported=len(pos),supported_exact=sum(r['exact'] for r in pos),wrong_supported=sum(r['accepted'] and not r['exact'] for r in pos),unsupported=len(neg),unsupported_rejected=sum(not r['accepted'] for r in neg),cases=cases)
def main():
    root,corepath,archive,out=map(pathlib.Path,sys.argv[1:]);torch.set_num_threads(2);out.mkdir(exist_ok=True)
    core=Digit();core.load_state_dict(load_file(str(corepath)));core.eval();frozen={k:v.clone() for k,v in core.state_dict().items()}
    rr=json.loads((root/'authored.json').read_text());panels={'authored_contract':rr};old=json.loads(archive.read_text())
    panels.update({k:v['cases'] for k,v in old['panels'].items()})
    result={k:assess(core,v) for k,v in panels.items()};assert equal(frozen,core.state_dict());assert result['authored_contract']['wrong_supported']==0
    report=dict(scope='closed arithmetic grammar baseline; no training; authored contract tests are not independent language qualification; archived panels regression only',core_sha256=hashlib.sha256(corepath.read_bytes()).hexdigest(),core_unchanged=True,actual_updates=0,panels=result,promotion='blocked')
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:{a:b for a,b in v.items() if a!='cases'} for k,v in result.items()},indent=2))
if __name__=='__main__':main()
