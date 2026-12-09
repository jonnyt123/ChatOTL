"""Compare fixed checkpoints; no model selection on test outcomes."""
import json
import router17 as v
import hybrid as h
import hybrid_v16 as v16
import challenge_v16 as c
r=v.Router(v.ROOT/'router-fp32.safetensors')
cal=v.calibration(r)
known=[(s,'unsupported' if k=='abstain' else k) for k,s,w in c.CASES if v16.normalize(s) not in {v16.normalize(x) for x,_ in v16.corpus()}]
train={s for s,_ in v.dataset()}
fresh=[(s,k) for s,k in v.examples(v.TEST) if v.norm(s) not in train]
assert len(known)==45 and len(fresh)==48
report={}
for fmt in ('fp32','int8'):
 for version,router in [('16',h.Router(v.ROOT/f'batch16-{fmt}.safetensors')),('17',v.Router(v.ROOT/f'router-{fmt}.safetensors'))]:
  for name,rows in [('known',known),('fresh',fresh)]:
   res=v.evaluate(router,rows,cal['temperature'] if version=='17' else 1.,cal['threshold'] if version=='17' else .65)
   report[f'{version}-{fmt}-{name}']=res
   print(version,fmt,name,{k:x for k,x in res.items() if k!='predictions'})
assert report['17-fp32-known']['correct']==34
assert report['17-fp32-fresh']['correct']==36
assert report['17-int8-fresh']['correct']==36
(v.ROOT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
(v.ROOT/'calibration.json').write_text(json.dumps(cal,indent=2)+'\n')
