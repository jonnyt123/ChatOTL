from pathlib import Path
s=Path('factcopy21.py').read_text()
# A reproducible source transformation; preserve prior files and all original parameters.
s=s.replace('import generator18 as old, copy19 as prior','import generator18 as old, copy19 as prior\nimport factcopy21 as v21')
s=s.replace("FILES=['fact21-fp32.safetensors','fact21-int8.safetensors','fact21-state.safetensors']","FILES=['fact22-fp32.safetensors','fact22-int8.safetensors','fact22-state.safetensors']")
s=s.replace('EXTRA=sorted(','''NEW_FORMS=[['which location does the file give for {name}','at which site can you find {name}','the listed address for {name} is what','show me the place associated with {name}','where does the record put {name}','what site contains {name}','where is {name} situated'],['what condition does the entry give for {name}','which state is associated with {name}','show the current stage for {name}','the status of {name} is recorded as what','what mode is {name} in','identify the state of {name}'],['which amount does the file give for {name}','how many items are associated with {name}','the quantity for {name} is recorded as what','give the number of units assigned to {name}','what total count belongs to {name}','show how many units {name} has']]
INDEPENDENT=[['according to the entry where would one find {name}','at what address does the file place {name}','which place is associated in the file with {name}'],['according to the entry in what condition is {name}','the present stage for {name} is listed as what','which status does the file associate with {name}'],['according to the file how many items does {name} have','what does the entry give as the quantity belonging to {name}','the number of units linked to {name} is what']]
SCHEMA_TRAIN=['color','material','weight','length','height','model','serial','category','temperature','pressure','version','capacity']
SCHEMA_TEST=['voltage','alloy','diameter','humidity','frequency','grade','torque','viscosity','density','speed','depth','rating']
GENERIC_TRAIN=['what is the {field} of {name}','give the {field} for {name}','which {field} is recorded for {name}','report the {field} listed for {name}']
GENERIC_TEST=['according to the record what is the {field} of {name}','the {field} listed for {name} is what','which entry gives the {field} for {name}']
TRAIN_FORMS=[a+b for a,b in zip(TRAIN_FORMS,NEW_FORMS)]
EXTRA=v21.EXTRA+sorted(''').replace("if w not in ID and w!='{name}'", "if w not in v21.QID and w!='{name}'")
s=s.replace("BASE_HASH=hashlib.sha256((ROOT/'base-state.safetensors').read_bytes()).hexdigest()","BASE_HASH=hashlib.sha256((ROOT/'fact21-state.safetensors').read_bytes()).hexdigest()")
s=s.replace("[BASE_HASH,TRAIN_FORMS,EXTRA,'factcopy21']","[BASE_HASH,TRAIN_FORMS,EXTRA,SCHEMA_TRAIN,GENERIC_TRAIN,'factcopy22-v1']")
s=s.replace(" or not set(w[1::2])<=set(old.FIELDS)","")
s=s.replace('ID[k],local[v],int(n in q)', 'ID.get(k,UNK),local[v],int(n in q),int(k in q)')
s=s.replace('f+[[0]*4]', 'f+[[0]*5]')
s=s.replace('self.qextra=nn.Embedding(len(EXTRA),48)','self.qextra=nn.Embedding(len(EXTRA),48);self.field_match=nn.Linear(1,64,bias=False)')
s=s.replace('x[:,:,3:4].float()],-1));mask','x[:,:,3:4].float()],-1))+self.field_match(x[:,:,4:5].float());mask')
s=s.replace('lr=.0015','lr=.001')
a=s.index('def train('); b=s.index('    if not 0<=start',a)
s=s[:a]+'''def generic(rng,fields,forms,count=None):
    names=[f'obj{rng.randrange(10**9)}' for _ in range(count or rng.randint(2,5))];target=rng.choice(names);field=rng.choice(fields);records=[];value=None
    for n in names:
        keys=rng.sample(fields,rng.randint(1,4))
        if n==target and field not in keys:keys.append(field)
        pairs=[(k,f'val{rng.randrange(10**9)}') for k in keys];rng.shuffle(pairs)
        if n==target:value=dict(pairs)[field]
        records.append(' '.join([n]+[w for pair in pairs for w in pair]))
    rng.shuffle(records);q=rng.choice(forms).format(field=field,name=target)
    return '<bos> records : '+' ; '.join(records)+' ; question : '+q+' ? answer :','the record lists '+value+' . <eos>'
def restore(out,resume):
    m,opt=setup();d=load_file(str(out/FILES[2] if resume else ROOT/'fact21-state.safetensors'))
    if bytes(d['fingerprint'].tolist()).decode()!=(FINGER if resume else v21.FINGER):raise ValueError('wrong checkpoint')
    weights={k[6:]:v for k,v in d.items() if k.startswith('model.')}
    if not resume:
        weights['qextra.weight']=torch.cat([weights['qextra.weight'],weights['emb.weight'][UNK].expand(len(EXTRA)-len(v21.EXTRA),-1)]);weights['field_match.weight']=torch.zeros(64,1)
    m.load_state_dict(weights)
    for n,p in m.named_parameters():
        if f'optim.{n}.step' in d:
            state={k:d[f'optim.{n}.{k}'] for k in ('step','exp_avg','exp_avg_sq')}
            if not resume and n=='qextra.weight':
                for k in ('exp_avg','exp_avg_sq'):state[k]=nn.functional.pad(state[k],(0,0,0,len(EXTRA)-len(v21.EXTRA)))
            opt.state[p]=state
    return m,opt,int(d['step'][0])
def train(out=ROOT,steps=900,resume=False):
    m,opt,start=restore(out,resume)
'''+s[b:]
s=s.replace('0<=start<=steps','600<=start<=steps').replace('random.Random(21000+step)','random.Random(22000+step)').replace('augment(old.TRAIN[rng.randrange(len(old.TRAIN))],rng) for _ in range(32)','generic(rng,SCHEMA_TRAIN,GENERIC_TRAIN) if rng.random()<.24 else augment(old.TRAIN[rng.randrange(len(old.TRAIN))],rng) for _ in range(32)')
s=s.replace('def evaluate(path):','''def independent():
    rows=[]
    for i,(p,a,f,v) in enumerate(v21.fresh()):
        facts,q=v21.parse(p);name=next(n for n,k,val in facts if n in q);q=INDEPENDENT[old.FIELDS.index(f)][(i//3)%3].format(name=name)
        rows.append((p.split(' ; question : ')[0]+' ; question : '+q+' ? answer :',a,f,v))
    return rows
def novel_schema():
    rng=random.Random(22991);return [(p,a,'arbitrary',a.split()[3]) for p,a in [generic(rng,SCHEMA_TEST,GENERIC_TEST,6+i%3) for i in range(120)]]
def evaluate(path):''')
s=s.replace("('fresh180',fresh())","('prior_fresh180',v21.fresh()),('fresh_families180',independent()),('unseen_schema120',novel_schema())")
s=s.replace('default=600','default=900').replace("f'fact21-{f}.safetensors'","f'fact22-{f}.safetensors'")
s=s.replace('"""Question-only learned vocabulary extension from exact Batch 20 optimizer state."""','"""Batch 22 learned question and field alignment, continued from exact Batch 21 optimizer state."""')
Path('factcopy22.py').write_text(s)
