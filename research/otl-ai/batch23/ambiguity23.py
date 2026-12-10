"""Challenge duplicate records with conflicting values and missing known fields."""
import json,random
import factcopy23 as f
rng=random.Random(23456);rows=[]
for i in range(60):
 p,a=f.generic(rng,f.SCHEMA_TEST,f.GENERIC_TEST,6);facts,q=f.parse(p);n=next(n for n,k,v in facts if n in q);k=next(k for ent,k,v in facts if ent==n and k in q)
 prefix,question=p.split(' ; question : ');rows.append((prefix+' ; '+n+' '+k+' conflicting_'+str(i)+' ; question : '+question,'ambiguous'))
for i in range(60):
 field=f.old.FIELDS[i%3];name='target_'+str(i);other='distractor_'+str(i);record=' '.join([name]+[w for k in f.old.FIELDS if k!=field for w in (k,'value_'+k)]);p='<bos> records : '+record+' ; '+other+' '+field+' unrelated ; question : '+f.old.QUESTIONS[i%3].format(name=name)+' ? answer :';rows.append((p,'missing_known'))
report={}
for fmt in ('fp32','int8'):
 m=f.load(f.ROOT/f'fact23-{fmt}.safetensors');out=[]
 for p,kind in rows:out.append({'prompt':p,'kind':kind,'answer':f.generate(m,p)})
 report[fmt]={k:{'abstained':sum(x['answer']=='<eos>' for x in out if x['kind']==k),'total':60} for k in ('ambiguous','missing_known')};report[fmt]['results']=out
print({k:{a:b for a,b in v.items() if a!='results'} for k,v in report.items()});(f.ROOT/'ambiguity-benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
