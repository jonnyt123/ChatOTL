"""Independent, fixed evaluation suite. No training on these prompts or answers."""
import math,re,random,json
import torch
import torch.nn.functional as F
NAMES=['Nora','Felix','Mira','Jonas','Tessa','Robin','Iris','Theo']
OBJECTS=['lantern','basket','ribbon','notebook','spoon','scarf','bell','cup']
COLORS=['red','blue','green','yellow']
PLACES=['garden','kitchen','shed','porch']
def cases():
    rng=random.Random(140041);out=[]
    for i in range(64):
        a,b=rng.sample(NAMES,2);o,p=rng.sample(OBJECTS,2);c,d=rng.sample(COLORS,2);u,v=rng.sample(PLACES,2)
        out.append({'kind':'entity','prompt':f'{a} carried a {c} {o}. {b} carried a {d} {p}. {a} looked at the','answer':f' {c} {o}','foil':f' {d} {p}'})
        out.append({'kind':'location','prompt':f'{a} put the {o} in the {u}. The {p} was in the {v}. To find the {o}, {a} went to the','answer':f' {u}','foil':f' {v}'})
        out.append({'kind':'instruction','prompt':f'Question: What color is the {o}? The {o} is {c}. The {p} is {d}.\nAnswer:','answer':f' {c}','foil':f' {d}'})
        out.append({'kind':'instruction','prompt':f'Write only the word {o}.\nAnswer:','answer':f' {o}','foil':f' {p}'})
    return out
@torch.no_grad()
def score(m,tok,context,prompt,answer):
    pre=[257]+tok.encode(prompt);a=tok.encode(answer)
    # Score tokens autoregressively; same prefix for both candidates.
    seq=pre+a;total=0.
    for j in range(len(pre),len(seq)):
        x=torch.tensor([seq[max(0,j-context):j]])
        total+=float(F.log_softmax(m(x)[0,-1],-1)[seq[j]])
    return total/max(1,len(a))
@torch.no_grad()
def evaluate(m,tok,context):
    m.eval();stats={};rows=[]
    for c in cases():
        a=score(m,tok,context,c['prompt'],c['answer']);b=score(m,tok,context,c['prompt'],c['foil'])
        d=stats.setdefault(c['kind'],{'n':0,'correct':0,'ties':0})
        d['n']+=1;d['correct']+=a>b;d['ties']+=a==b
        rows.append({**c,'answer_score':a,'foil_score':b})
    for d in stats.values():d['accuracy']=d['correct']/d['n']
    return {'scope':'procedurally constructed unseen forced-choice diagnostic; not free-form instruction competence','metrics':stats,'cases':rows}
PROMPTS=['Nora took a small lantern into the garden.','Felix promised to return the lost basket to Mira.','A tiny bird was afraid to fly across the river.','Tessa found a note under the blue cup.','The old baker had forgotten where he put the key.','Robin wanted to fix a broken toy before dinner.','Theo planted a seed and waited for rain.','Iris heard someone knocking on the shed door.']
@torch.no_grad()
def generate(m,tok,context,prompt,mode,seed):
    m.eval();ids=[257]+tok.encode(prompt);new=[];g=torch.Generator().manual_seed(seed);stop=False
    for _ in range(180):
        z=m(torch.tensor([ids[-context:]]))[0,-1].clone();z[[256,257,258]]=-float('inf')
        if mode=='greedy':j=int(z.argmax())
        else:
            if mode=='top40-repeat':
                for k in set(new[-64:]):
                    z[k]=z[k]/1.15 if z[k]>0 else z[k]*1.15
                if len(new)>=2:
                    pair=tuple(new[-2:])
                    for i in range(len(new)-2):
                        if tuple(new[i:i+2])==pair:z[new[i+2]]=-float('inf')
            values,indices=z.topk(40);j=int(indices[torch.multinomial((values/.8).softmax(0),1,generator=g)])
        if j==259:stop=True;break
        new.append(j);ids.append(j)
    s=tok.decode(new);w=re.findall(r"\w+",s.lower());tri=list(zip(w,w[1:],w[2:]))
    return {'prompt':prompt,'mode':mode,'seed':seed,'completion':s,'tokens':len(new),'eos':stop,'trigram_repetition':1-len(set(tri))/len(tri) if tri else None,'words':len(w)}
def generations(m,tok,context):
    rows=[generate(m,tok,context,p,mode,14000+i) for i,p in enumerate(PROMPTS) for mode in ('greedy','top40','top40-repeat')]
    metrics={}
    for mode in ('greedy','top40','top40-repeat'):
        r=[x for x in rows if x['mode']==mode];v=[x['trigram_repetition'] for x in r if x['trigram_repetition'] is not None]
        metrics[mode]={'mean_trigram_repetition':sum(v)/max(1,len(v)),'eos_rate':sum(x['eos'] for x in r)/len(r),'mean_words':sum(x['words'] for x in r)/len(r)}
    return {'metrics':metrics,'samples':rows}
