from pathlib import Path
s=Path('factcopy23.py').read_text().replace('import factcopy22 as v22','import factcopy22 as v22\nimport factcopy23 as v23').replace('fact23-','fact27-')
s=s.replace("ROOT/'fact22-state.safetensors'","ROOT/'fact23-state.safetensors'").replace('else v22.FINGER','else v23.FINGER').replace('len(v22.EXTRA)','len(v23.EXTRA)').replace(";weights['bag.weight']=torch.zeros(64,48)",'')
s=s.replace("EXTRA=v22.EXTRA+sorted({w for phrase in sum(CUES,[])+PREFIX+SUFFIX for w in phrase.split() if w not in v22.QID and w!='{name}'})", "MORE=[['whereabouts','located','stationed','resides','position','address','site'],['classification','classified','phase','standing','condition','stage','state'],['aggregate','tally','inventory','quantity','total','stock','units']]\nEXTRA=v23.EXTRA+sorted({w for w in sum(MORE,[]) if w not in v23.QID})")
s=s.replace("'factcopy23-v1'","MORE,'factcopy27-v1'").replace('lr=.0008','lr=.00045').replace('steps=1500','steps=1800').replace('900<=start<=steps<=2000','1500<=start<=steps<=2400').replace('23000+step','27000+step').replace('default=1500','default=1800')
a=s.index('def sample(rng):');b=s.index('def train(',a)
s=s[:a]+'''def sample(rng):
    if rng.random()<.55:return v23.sample(rng)
    row=old.TRAIN[rng.randrange(len(old.TRAIN))];p,a=augment(row,rng);facts,q=parse(p);name=next(n for n,k,v in facts if n in q);field=old.FIELDS.index(row[2]);cue=rng.choice(MORE[field]);question=rng.choice(['identify the '+cue+' for '+name,'what '+cue+' is associated with '+name,name+' has which '+cue,'report '+cue+' recorded for '+name,'tell me '+cue+' belonging to '+name])
    return p.split(' ; question : ')[0]+' ; question : '+question+' ? answer :',a
'''+s[b:]
a=s.index('def evaluate(path):');s=s[:a]+'''def fresh27():
    forms=[['where is the recorded whereabouts of {name}','which site has {name} been stationed at','the address assigned to {name} is which one'],['which classification describes {name} in this entry','in which phase does the record place {name}','what standing is reported for {name}'],['what tally is recorded against {name}','the aggregate for {name} comes to what','which inventory quantity is listed against {name}']];rows=[]
    for i,(p,a,f,v) in enumerate(v23.fresh()):
        facts,q=parse(p);name=next(n for n,k,val in facts if n in q);q=forms[old.FIELDS.index(f)][(i//3)%3].format(name=name);rows.append((p.split(' ; question : ')[0]+' ; question : '+q+' ? answer :',a,f,v))
    return rows
'''+s[a:];s=s.replace("('missing120',missing())]","('missing120',missing()),('fresh27',fresh27())]")
Path('factcopy27.py').write_text(s)
