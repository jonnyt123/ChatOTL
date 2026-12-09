"""Reconstruct the historical 120-question regression set from the original deterministic generator."""
import json
from pathlib import Path
import factcopy20 as f
forms=['which location contains {name}','tell me the recorded status for {name}','give the recorded count for {name}']
rows=[]
for p,a,field,value in f.novel():
    prefix,q=p.split(' ; question : ')
    facts,question=f.parse(p)
    name=next(n for n,k,v in facts if n in question)
    p=prefix+' ; question : '+forms[f.old.FIELDS.index(field)].format(name=name)+' ? answer :'
    rows.append({'prompt':p,'expected':a})
Path('prior-paraphrases.json').write_text(json.dumps({'fp32':{'results':rows}},indent=2)+'\n')
