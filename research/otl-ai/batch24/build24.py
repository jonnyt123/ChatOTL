from pathlib import Path
s=Path('factcopy23.py').read_text().replace('import factcopy22 as v22','import factcopy22 as v22\nimport factcopy23 as v23').replace('fact23-','fact24-')
s=s.replace("ROOT/'fact22-state.safetensors'","ROOT/'fact23-state.safetensors'").replace("'factcopy23-v1'","'factcopy24-v1'").replace('else v22.FINGER','else v23.FINGER').replace('len(v22.EXTRA)','len(v23.EXTRA)')
s=s.replace("EXTRA=v22.EXTRA+sorted({w for phrase in sum(CUES,[])+PREFIX+SUFFIX for w in phrase.split() if w not in v22.QID and w!='{name}'})", "EXTRA=v23.EXTRA+sorted(set('whereabouts stationed based housed located presently classification phase situation standing readiness progress aggregate tally stock inventory balance holdings assigned'.split())-set(v23.QID))")
s=s.replace('int(k in q)] for n,k,v in facts]', 'int(k in q),int(len({val for ent,key,val in facts if ent==n and key==k})>1)] for n,k,v in facts]').replace('f+[[0]*5]','f+[[0]*6]')
s=s.replace('self.bag=nn.Linear(48,64,bias=False)','self.bag=nn.Linear(48,64,bias=False);self.evidence=nn.Sequential(nn.Linear(131,48),nn.Tanh(),nn.Linear(48,24),nn.Tanh());self.abstain=nn.Linear(64+48+4,1)')
s=s.replace('        return p.clamp_min(1e-9).log()', '''        # Every fact competes; observational features are supplied to a learned EOS gate.
        e=self.evidence(torch.cat([keys,qh[:,None,:].expand(-1,x.shape[1],-1),x[:,:,3:6].float()],-1));valid=(~mask).unsqueeze(-1);mean=(e*valid).sum(1)/valid.sum(1).clamp_min(1);mx=e.masked_fill(~valid,-1e9).amax(1)
        mentioned=x[:,:,3].bool()&~mask;distinct=(mentioned.unsqueeze(2)&mentioned.unsqueeze(1)&(x[:,:,0].unsqueeze(2)!=x[:,:,0].unsqueeze(1))).any(dim=(1,2)).float()
        stats=torch.stack([mentioned.sum(1).float().clamp_max(12)/12,distinct,(x[:,:,5].float()*mentioned).amax(1),(x[:,:,4].float()*mentioned).amax(1)],-1)
        a=self.abstain(torch.cat([qh,mean,mx,stats],-1)).sigmoid()[:,None,:]*(d==ID['<bos>']).unsqueeze(-1);eos=torch.zeros_like(p);eos[:,:,ID['<eos>']]=1
        return ((1-a)*p+a*eos).clamp_min(1e-9).log()''')
s=s.replace("weights['bag.weight']=torch.zeros(64,48)","initial=m.state_dict();initial.update(weights);initial['abstain.weight'].zero_();initial['abstain.bias'].fill_(-6);weights=initial")
s=s.replace('lr=.0008','lr=.0007').replace('steps=1500','steps=2100').replace('900<=start<=steps<=2000','1500<=start<=steps<=3000').replace('23000+step','24000+step').replace('default=1500','default=2100')
a=s.index('def sample(rng):');b=s.index('def train(',a)
s=s[:a]+'''CUES24=[['where','location','address','place','whereabouts','stationed','based','housed','located'],['state','status','condition','stage','classification','phase','situation','standing','readiness','progress'],['number','amount','quantity','count','aggregate','tally','stock','inventory','balance','holdings']]
def canonical(rng,kind='positive',test=False):
    names=[('test' if test else 'train')+str(rng.randrange(10**9)) for _ in range(rng.randint(3,8))];name=rng.choice(names);i=rng.randrange(3);field=old.FIELDS[i];records={}
    for n in names:
        pairs=[(k,'value'+str(rng.randrange(10**9))) for k in old.FIELDS if rng.random()>.25 or (n==name and k==field)];records[n]=pairs or [(rng.choice(old.FIELDS),'value'+str(rng.randrange(10**9))) ]
    val=dict(records[name])[field];q=rng.choice([old.QUESTIONS[i],*TRAIN_FORMS[i]]).format(name=name)
    if rng.random()<.6:q=rng.choice(['give me','please report','identify','what is','tell me','find'])+' '+rng.choice(CUES24[i])+' '+rng.choice(SUFFIX).format(name=name)
    answer=old.ANSWERS[i].format(name=name,value=val)+' <eos>'
    if kind=='missing':records[name]=[(k,v) for k,v in records[name] if k!=field] or [(old.FIELDS[(i+1)%3],'other'+str(rng.randrange(10**9)))];answer='<eos>'
    if kind=='two_entities':q+=' and '+rng.choice([n for n in names if n!=name]);answer='<eos>'
    rows=[]
    for n,pairs in records.items():rng.shuffle(pairs);rows.append(' '.join([n]+[w for pair in pairs for w in pair]))
    if kind=='ambiguous':rows.append(name+' '+field+' conflict'+str(rng.randrange(10**9)));answer='<eos>'
    rng.shuffle(rows);return '<bos> records : '+' ; '.join(rows)+' ; question : '+q+' ? answer :',answer

def sample(rng):
    z=rng.random()
    if z<.12:return canonical(rng,'missing')
    if z<.24:return canonical(rng,'ambiguous')
    if z<.29:return canonical(rng,'two_entities')
    if z<.46:return canonical(rng)
    return v23.sample(rng)
'''+s[b:]
a=s.index('def evaluate(path):')
s=s[:a]+'''def negative_tests(kind):
    rng=random.Random(24991+['positive','missing','ambiguous','two_entities'].index(kind));return [(p,a,kind,'') for p,a in [canonical(rng,kind,True) for _ in range(120)]]
def earlier_negative(kind):
    return [(r['prompt'],'<eos>',kind,'') for r in json.loads((ROOT/'prior-ambiguity.json').read_text())['fp32']['results'] if r['kind']==kind]
def independent24():
    forms=[['what are the whereabouts recorded for {name}','{name} can be located at which site','identify the place where one finds {name}'],['what classification is {name} currently under','{name} has reached which stage of progress','how would the recorded state of {name} be described'],['which tally is associated with {name}','how large is the recorded inventory of {name}','the total number assigned to {name} equals what']];rows=[]
    for i,(p,a,f,v) in enumerate(v23.fresh()):
        facts,q=v23.parse(p);name=next(n for n,k,val in facts if n in q);q=forms[old.FIELDS.index(f)][(i//3)%3].format(name=name);rows.append((p.split(' ; question : ')[0]+' ; question : '+q+' ? answer :',a,f,v))
    return rows
'''+s[a:]
s=s.replace("('missing120',missing())]","('missing120',missing()),('independent24',independent24()),('prior_ambiguous',earlier_negative('ambiguous')),('prior_missing_known',earlier_negative('missing_known'))]+[('fresh_'+k,negative_tests(k)) for k in ('positive','missing','ambiguous','two_entities')]")
s=s.replace('Batch 23 compositional question residual, continued from exact Batch 22 optimizer state.','Batch 24 learned evidence-conditioned abstention, continued from Batch 23 optimizer state.')
Path('factcopy24.py').write_text(s)
