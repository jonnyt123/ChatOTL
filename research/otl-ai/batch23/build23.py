from pathlib import Path
s=Path('factcopy22.py').read_text()
s=s.replace('import factcopy21 as v21','import factcopy21 as v21\nimport factcopy22 as v22').replace('fact22-','fact23-')
a=s.index('EXTRA=v21.EXTRA'); b=s.index('QID=',a)
s=s[:a]+'''CUES=[['where','location','address','place','site','position','situated'],['status','state','condition','stage','mode'],['count','quantity','amount','number','how many','total','units']]
PREFIX=['please tell me','can you identify','from the available entry indicate','report','i need to know','provide','what does the file say about']
SUFFIX=['for {name}','of {name}','associated with {name}','belonging to {name}','in the case of {name}']
EXTRA=v22.EXTRA+sorted({w for phrase in sum(CUES,[])+PREFIX+SUFFIX for w in phrase.split() if w not in v22.QID and w!='{name}'})
'''+s[b:]
s=s.replace("ROOT/'fact21-state.safetensors'","ROOT/'fact22-state.safetensors'").replace("[BASE_HASH,TRAIN_FORMS,EXTRA,SCHEMA_TRAIN,GENERIC_TRAIN,'factcopy22-v1']","[BASE_HASH,TRAIN_FORMS,EXTRA,CUES,PREFIX,SUFFIX,SCHEMA_TRAIN,GENERIC_TRAIN,'factcopy23-v1']")
s=s.replace('self.field_match=nn.Linear(1,64,bias=False)','self.field_match=nn.Linear(1,64,bias=False);self.bag=nn.Linear(48,64,bias=False)').replace('qh=qout[torch.arange(q.shape[0]),(q!=0).sum(1)-1];','qh=qout[torch.arange(q.shape[0]),(q!=0).sum(1)-1]+self.bag((qe*(q!=0).unsqueeze(-1)).sum(1)/(q!=0).sum(1,keepdim=True).clamp_min(1));')
s=s.replace('else v21.FINGER','else v22.FINGER').replace('len(v21.EXTRA)','len(v22.EXTRA)').replace("weights['field_match.weight']=torch.zeros(64,1)","weights['bag.weight']=torch.zeros(64,48)").replace('lr=.001)','lr=.0008)').replace('steps=900','steps=1500').replace('600<=start','900<=start').replace('22000+step','23000+step')
a=s.index('def train(')
s=s[:a]+'''def sample(rng):
    if rng.random()<.30:
        p,a=generic(rng,SCHEMA_TRAIN,GENERIC_TRAIN)
        if rng.random()<.22:
            facts,q=parse(p);name=next(n for n,k,v in facts if n in q);field=next(k for n,k,v in facts if n==name and k in q)
            target=name if rng.random()<.5 else field
            q=[('absent'+str(rng.randrange(10**9))) if w==target else w for w in q]
            p=p.split(' ; question : ')[0]+' ; question : '+' '.join(q)+' ? answer :';a='<eos>'
        return p,a
    row=old.TRAIN[rng.randrange(len(old.TRAIN))];p,a=augment(row,rng)
    if rng.random()<.72:
        facts,q=parse(p);name=next(n for n,k,v in facts if n in q);field=old.FIELDS.index(row[2]);cue=rng.choice(CUES[field]);tail=rng.choice(SUFFIX).format(name=name)
        question=rng.choice(PREFIX)+' '+cue+' '+tail
        if rng.random()<.35:question=name+' '+rng.choice(PREFIX)+' '+cue
        p=p.split(' ; question : ')[0]+' ; question : '+question+' ? answer :'
    return p,a
'''+s[a:]
s=s.replace('generic(rng,SCHEMA_TRAIN,GENERIC_TRAIN) if rng.random()<.24 else augment(old.TRAIN[rng.randrange(len(old.TRAIN))],rng)','sample(rng)').replace('default=900','default=1500')
a=s.index('def evaluate(path):')
s=s[:a]+'''def new_families():
    forms=[['could you establish the whereabouts of {name}','in which place would {name} be found','{name} is assigned to what location'],['how is {name} currently classified by state','what stage has {name} reached','{name} has which recorded condition'],['what is the aggregate number for {name}','how many units belong to {name} in the record','{name} has what listed quantity']]
    rows=[]
    for i,(p,a,f,v) in enumerate(v22.fresh()):
        facts,q=v22.parse(p);name=next(n for n,k,val in facts if n in q);q=forms[old.FIELDS.index(f)][(i//3)%3].format(name=name)
        rows.append((p.split(' ; question : ')[0]+' ; question : '+q+' ? answer :',a,f,v))
    return rows
def missing():
    rng=random.Random(23999);rows=[]
    for i in range(120):
        p,a=generic(rng,SCHEMA_TEST,GENERIC_TEST,6+i%3);facts,q=parse(p);name=next(n for n,k,v in facts if n in q);field=next(k for n,k,v in facts if n==name and k in q)
        target=name if i%2 else field;q=[('unlisted_'+str(i)) if w==target else w for w in q];p=p.split(' ; question : ')[0]+' ; question : '+' '.join(q)+' ? answer :';rows.append((p,'<eos>','missing',''))
    return rows
'''+s[a:]
s=s.replace("('unseen_schema120',novel_schema())","('unseen_schema120',novel_schema()),('new_families180',new_families()),('missing120',missing())").replace('Batch 22 learned question and field alignment, continued from exact Batch 21 optimizer state.','Batch 23 compositional question residual, continued from exact Batch 22 optimizer state.')
Path('factcopy23.py').write_text(s)
