from pathlib import Path
s=Path('factcopy27.py').read_text().replace('import factcopy23 as v23','import factcopy23 as v23\nimport factcopy27 as v27').replace('fact27-','fact28-')
s=s.replace("ROOT/'fact23-state.safetensors'","ROOT/'fact27-state.safetensors'").replace('else v23.FINGER','else v27.FINGER').replace('len(v23.EXTRA)','len(v27.EXTRA)').replace('EXTRA=v23.EXTRA+','EXTRA=v27.EXTRA+').replace('not in v23.QID','not in v27.QID')
s=s.replace("'whereabouts','located','stationed','resides','position','address','site'","'whereabouts','located','stationed','resides','position','address','site','placement','destination','situated','based','location'").replace("'classification','classified','phase','standing','condition','stage','state'","'classification','classified','phase','standing','condition','stage','state','readiness','progress','status','mode'").replace("'aggregate','tally','inventory','quantity','total','stock','units'","'aggregate','tally','inventory','quantity','total','stock','units','number','count','amount','balance'")
s=s.replace('factcopy27-v1','factcopy28-v1').replace('lr=.00045','lr=.00035').replace('steps=1800','steps=2150').replace('1500<=start<=steps<=2400','1800<=start<=steps<=3000').replace('27000+step','28000+step').replace('default=1800','default=2150')
a=s.index('def sample(rng):');b=s.index('def train(',a)
s=s[:a]+'''def sample(rng):
    if rng.random()<.60:return v27.sample(rng)
    row=old.TRAIN[rng.randrange(len(old.TRAIN))];p,a=augment(row,rng);facts,q=parse(p);name=next(n for n,k,v in facts if n in q);field=old.FIELDS.index(row[2]);cue=rng.choice(MORE[field]);question=rng.choice(['the recorded '+cue+' of '+name+' is what','which '+cue+' does the entry assign to '+name,'can you establish '+name+' '+cue,'what does the entry specify as '+cue+' for '+name,'in the case of '+name+' identify the '+cue])
    return p.split(' ; question : ')[0]+' ; question : '+question+' ? answer :',a
'''+s[b:]
a=s.index('def evaluate(path):');s=s[:a]+'''def fresh28():
    forms=[['at which destination does the register place {name}','what whereabouts are specified in the entry for {name}','the documented placement of {name} is where'],['which phase is attributed to {name} by the register','the entry indicates what readiness for {name}','describe the standing recorded against {name}'],['what inventory balance does the register attribute to {name}','the entry gives what aggregate for {name}','how many units are listed under {name}']];rows=[]
    for i,(p,a,f,v) in enumerate(v27.fresh()):
        facts,q=parse(p);name=next(n for n,k,val in facts if n in q);q=forms[old.FIELDS.index(f)][(i//3)%3].format(name=name);rows.append((p.split(' ; question : ')[0]+' ; question : '+q+' ? answer :',a,f,v))
    return rows
'''+s[a:];s=s.replace("('fresh27',fresh27())]","('fresh27',fresh27()),('fresh28',fresh28())]")
Path('factcopy28.py').write_text(s)
