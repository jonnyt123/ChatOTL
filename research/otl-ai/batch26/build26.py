from pathlib import Path
s=Path('gate25.py').read_text().replace('gate25-v1','gate26-v1').replace('gate-fp32','evidence26-fp32').replace('gate-int8','evidence26-int8').replace('gate-state','evidence26-state')
s=s.replace('import factcopy24f as synth','import factcopy24f as synth\nimport gate25 as previous')
s=s.replace("FORMS=[", "FORMS=[")
s=s.replace("'locate the position of {n}'", "'where is {n}','where can {n} be found','which location contains {n}','locate the position of {n}'").replace("'tell me the condition of {n}'", "'what is the status of {n}','what state is {n} in','tell me the condition of {n}'").replace("'give the number of units for {n}'", "'how many units of {n}','what count is listed for {n}','give the number of units for {n}'")
s=s.replace("'where would one locate {n}'", "'where is {n}','where would one locate {n}'").replace("'which condition is recorded for {n}'", "'what is the status of {n}','which condition is recorded for {n}'").replace("'what is the count assigned to {n}'", "'how many units of {n}','what is the count assigned to {n}'")
s=s.replace("SCHEMAS=[base.SCHEMA_TRAIN,['finish','duration','thickness','width','volume','hardness'],base.SCHEMA_TEST]", "SCHEMAS=[base.SCHEMA_TRAIN,['finish','duration','thickness','width','volume','hardness'],['resistance','wavelength','tolerance','texture','radius','reflectance']]")
a=s.index('def make(');b=s.index('def feature(',a)
s=s[:a]+'''def make(seed,split,count):
 rng=random.Random(seed);rows=[]
 for i in range(count//5):
  generic=i%2==1;fields=SCHEMAS[split] if generic else FIELDS;field=rng.choice(fields);label=3 if generic else FIELDS.index(field)
  names=[f'e{split}_{i}_{j}' for j in range(rng.randint(2,8))];target=rng.choice(names);records={}
  for n in names:
   keys=rng.sample(fields,rng.randint(1,min(4,len(fields))))
   if n==target and field not in keys:keys.append(field)
   records[n]=[(k,f'v{rng.randrange(10**9)}') for k in keys]
  value=dict(records[target])[field]
  forms=[['what is the {f} of {n}','give the {f} for {n}','report the {f} listed for {n}'],['which {f} is listed for {n}','the {f} for {n} is what','according to the file what is the {f} of {n}'],['what does the record specify for the {f} of {n}','give the recorded {f} associated with {n}']]
  q=rng.choice(forms[split]).format(f=field,n=target) if generic else rng.choice([FORMS,CAL,TEST][split][label]).format(n=target)
  answer=('the record lists '+value+' . <eos>' if generic else base.old.ANSWERS[label].format(name=target,value=value)+' <eos>')
  for kind in KINDS:
   rr={n:list(pairs) for n,pairs in records.items()};qq=q
   if kind=='missing':rr[target]=[(k,v) for k,v in rr[target] if k!=field] or [(next(k for k in fields if k!=field),'other')]
   if kind=='ambiguous':qq+=' and '+next(n for n in names if n!=target)
   if kind=='absent':qq=qq.replace(target,'absent_entity')
   items=[]
   for n,pairs in rr.items():rng.shuffle(pairs);items.append(' '.join([n]+[w for pair in pairs for w in pair]))
   if kind=='conflict':items.append(target+' '+field+' conflicting_value')
   rng.shuffle(items);p='<bos> records : '+' ; '.join(items)+' ; question : '+qq+' ? answer :'
   rows.append((p,answer if kind=='positive' else '<eos>',label,kind))
 return rows
'''+s[b:]
s=s.replace('return np.concatenate([pr,e,(pr[:,:,None]*e[:,:8].reshape(-1,4,2)).reshape(-1,8)],1)','pair=e[:,:8].reshape(-1,4,2);missing=pr*(1-pair[:,:,0]);conflict=pr*pair[:,:,1];return np.concatenate([pr,e,missing,conflict,missing.sum(1,keepdims=True),conflict.sum(1,keepdims=True)],1)')
s=s.replace('steps=400','steps=600').replace('make(2502,0,3000)','make(26001,0,6000)').replace('range(400)','range(700)').replace('w-=.8*(x.T@err+.001*w);b-=.8*err.sum(0)','w-=1.5*(x.T@err+.0001*w);b-=1.5*err.sum(0)').replace('np.zeros(23,np.float32)','np.zeros(xx.shape[1],np.float32)').replace('g-=.7*(xx.T@err+.001*g);c-=.7*err.sum()','g-=1.2*(xx.T@err+.0001*g);c-=1.2*err.sum()')
s=s.replace('cal=make(2504,1,600);fresh=make(2505,2,600)','cal=make(26002,1,1200);fresh=make(26003,2,1200)').replace("'fresh600':fresh", "'fresh1200':fresh").replace("name=='fresh600'", "name=='fresh1200'").replace("'gate-benchmark.json'", "'evidence26-benchmark.json'").replace('train(d,137);train(d,400,True)','train(d,213);train(d,600,True)')
s=s.replace("f'gate-{fmt}.safetensors'","f'evidence26-{fmt}.safetensors'")
Path('gate26.py').write_text(s)
