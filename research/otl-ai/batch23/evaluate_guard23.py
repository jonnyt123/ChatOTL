import json
import factcopy23 as f
from provenance23 import guarded
b=json.loads((f.ROOT/'benchmark.json').read_text());amb=json.loads((f.ROOT/'ambiguity-benchmark.json').read_text());out={}
for fmt in ('fp32','int8'):
 m=f.load(f.ROOT/f'fact23-{fmt}.safetensors');out[fmt]={}
 for key,group in b[fmt].items():
  if not isinstance(group,dict):continue
  rows=group['results'];res=[guarded(m,r['prompt']) for r in rows];out[fmt][key]={'correct':sum(a==r['expected'] for a,r in zip(res,rows)),'abstained':res.count('<eos>'),'incorrect_nonabstained':sum(a!='<eos>' and a!=r['expected'] for a,r in zip(res,rows)),'total':len(rows)}
 for kind in ('ambiguous','missing_known'):
  rows=[r for r in amb[fmt]['results'] if r['kind']==kind];res=[guarded(m,r['prompt']) for r in rows];out[fmt][kind]={'abstained':res.count('<eos>'),'total':len(rows)}
print(json.dumps(out,indent=2));(f.ROOT/'guard-benchmark.json').write_text(json.dumps(out,indent=2)+'\n')
