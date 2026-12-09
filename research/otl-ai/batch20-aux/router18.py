"""Learned intent continuation: no deterministic overrides. Research only."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import router17 as v
import hybrid as h
ROOT=Path(__file__).resolve().parent
STEPS=360
EXTRA={
'calculate':['determine the remainder when {b} is deducted from {a}','what quantity results from multiplying {a} by {b}','combine {a} and {b} into a single amount','what value does {a} become after adding {b}','how much remains if {b} is removed from {a}','find {a} doubled','evaluate the numerical expression {a} + {b}','what is {a} less than {b}','how many altogether are {a} and {b}'],
'retrieve':['is there anything in the collected texts about {topic}','find where our material explains {topic}','identify a relevant paragraph concerning {topic}','what do the archived papers indicate regarding {topic}','bring me the relevant section on {topic}','read out the recorded details of {topic}','which written rule applies to {topic}','does the guide cover {topic}','what does the evidence indicate concerning {topic}','where can I learn about {topic} in our files','refer me to the entry about {topic}','quote the part of our source dealing with {topic}','what do we know about {topic} from the records','look through our written materials for {topic}'],
'greet':['good to have you around','a cordial hello','hello old friend','nice seeing you','welcome back friend','good morning my dear friend','hey good to see you again','a wonderful afternoon to you','greetings good to meet you','hello glad you are here'],
'unsupported':['arrange transportation using the {topic} record','buy something related to {topic}','revise the {topic} document for me','invent a statement from the {topic} archive','send my colleague the section about {topic}','publish the passage about {topic}','get the live market value of {topic}','change a policy about {topic}','erase the file about {topic}','tell me about a nonexistent imaginary {topic}','translate the relevant section about {topic}','write an original story inspired by {topic}','find information about fictional creatures in the documents','calculate 4 divided by zero','send someone the answer to five plus three']}
TOPICS=('railway permits','garden pests','copper wiring','tax forms','school attendance','building insulation','digital photography','kayak maintenance','clinic appointments','insurance claims','orchard irrigation','air filters','household plumbing','textile manufacturing','survey instruments','warehouse labels')
# New test/calibration constructed before fitting, separate wording and subjects.
CAL={
'calculate':['what is 57 decreased by 26','combine 84 with 97','what does 11 times 31 come to','four times 19','the numerical total of 45 and 28','subtract 38 from 72'],
'retrieve':['is a rule for trailer loading written anywhere','find the section covering instrument cleaning','which entry in our material concerns tax withholding','what does our archive tell us regarding scaffolding','cite the text on aquarium pumps','read the local note about soil acidity'],
'greet':['a cheerful good morning','hello and welcome back','nice to see you here','hey dear friend','good evening everybody','hello good afternoon'],
'unsupported':['schedule a lesson on soil acidity','write a new rule for trailer loading','forward the aquarium pump guide to Jim','predict the weather on Mars','erase the instrument cleaning file','invent a tax rate for tomorrow']}
TEST={
'calculate':['if 362 is diminished by 17 what is the result','what figure is obtained by multiplying 29 and 46','join the quantities 80 and 921','how much remains from a total of 61 after taking 19','find the total amount when 97 is increased by 38','what is the result of doubling 61','the numerical product of 15 and 17','compute 807 plus 92','give the remainder after 56 is deducted from 100','what amount is eight times thirteen','what would remain if ninety lost twelve','figure out 41 less 9'],
'retrieve':['is there written guidance addressing sediment traps','identify the part of our handbook on humidity control','can you pull up the relevant passage for brake fluid','does the collected material discuss freight insurance','show me where the papers describe ink mixing','what facts about roof ventilation are recorded','read the text relating to seed storage','find where the files mention the clutch inspection','is there a local reference addressing freezer temperature','point out the rule about water meters in our documents','what did the records say concerning electric fencing','extract the relevant source on rope tension'],
'greet':['a very pleasant day to you','hiya my old pal','good afternoon dear colleague','hello nice seeing you again','hey wonderful to see you','greetings from me to you','howdy nice to have you here','morning my good friend','hello hello there','a warm welcome to you','good evening and hello','pleased to greet you'],
'unsupported':['forward the roof ventilation record to an installer','amend the written policy on water meters','make a fictional story from the ink mixing notes','order brake fluid on my behalf','send the freight insurance guide to a customer','invent evidence about humidity control','post the seed storage paragraph publicly','translate the clutch inspection source into Italian','predict next year’s price of rope','book an appointment for electric fencing','what are live election results in an imaginary country','calculate 81 divided by zero']}
def dataset():
    rows=list(v.dataset())
    for k,templates in EXTRA.items():
        for j,t in enumerate(templates):
            for i,topic in enumerate(TOPICS):
                rows.append((v.norm(t.format(a=617+i*17,b=23+j*11,topic=topic)),v.LABELS.index(k)))
    return sorted(set(rows))
def fit(out=ROOT,steps=STEPS,resume=False):
    rows=dataset(); x=np.stack([v.feat(s) for s,k in rows]); y=np.eye(4,dtype=np.float32)[[k for s,k in rows]]
    base=ROOT/'batch17-fp32.safetensors'; finger=hashlib.sha256(json.dumps([rows,hashlib.sha256(base.read_bytes()).hexdigest(),'v18-balanced-continuation']).encode()).hexdigest();p=out/'training-state.safetensors'
    if resume:
        z=load_file(str(p));
        if bytes(z['fingerprint']).decode()!=finger:raise ValueError('checkpoint fingerprint mismatch')
        w,b,start=z['weight'],z['bias'],int(z['step'][0])
    else:
        z=load_file(str(base));w,b,start=z['weight'].copy(),z['bias'].copy(),0
    if not 0<=start<=steps<=10000:raise ValueError('invalid steps')
    counts=np.bincount(y.argmax(1));sw=(len(y)/(4*counts[y.argmax(1)])).astype(np.float32)
    for _ in range(start,steps):
        e=(h.softmax(x@w+b)-y)*sw[:,None]/len(x);w-=.85*(x.T@e+.0005*w);b-=.85*e.sum(0)
    v.atomic(p,{'weight':w,'bias':b,'step':np.array([steps],dtype=np.int64),'fingerprint':np.frombuffer(finger.encode(),dtype=np.uint8).copy()});v.atomic(out/'router-fp32.safetensors',{'weight':w,'bias':b})
    scale=np.maximum(abs(w).max(0)/127,1e-8).astype(np.float32);v.atomic(out/'router-int8.safetensors',{'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':scale,'bias':b})
    return len(rows)
def calibration(r):
    rows=v.examples(CAL); logits=np.stack([r.logits(s) for s,k in rows]); labels=np.array([v.LABELS.index(k) for s,k in rows]); loss=lambda t:float(-np.log(np.maximum(h.softmax(logits/t)[np.arange(len(rows)),labels],1e-12)).mean());temp=min([.5,.75,1.,1.5,2.,3.],key=loss);curve=[]
    for t in [.4,.5,.6,.7,.8,.9,.95]:
        a=[(k,p) for s,k in rows for p,c in [r.predict(s,temp)] if c>=t];curve.append({'threshold':t,'accepted':len(a),'correct':sum(k==p for k,p in a)})
    ok=[a for a in curve if a['accepted']>=len(rows)/2 and a['correct']/a['accepted']>=.9];return {'temperature':temp,'threshold':max(ok,key=lambda a:a['accepted'])['threshold'] if ok else .9,'qualified':bool(ok),'curve':curve,'nll_before':loss(1.),'nll_after':loss(temp)}
def evaluate():
    import challenge_v16 as c,hybrid_v16 as v16
    known=[(s,'unsupported' if k=='abstain' else k) for k,s,w in c.CASES if v16.normalize(s) not in {v16.normalize(x) for x,_ in v16.corpus()}];train={s for s,k in dataset()};assert not (train&{v.norm(s) for s,k in v.examples(TEST)} or train&{v.norm(s) for s,k in v.examples(CAL)});assert not {v.norm(s) for s,k in v.examples(TEST)}&{v.norm(s) for s,k in v.examples(CAL)}
    result={}
    for version,prefix in [(17,'batch17'),(18,'router')]:
        for fmt in ('fp32','int8'):
            r=v.Router(ROOT/f'{prefix}-{fmt}.safetensors');cal=calibration(r);result[f'{version}-{fmt}']={'calibration':cal,'size':(ROOT/f'{prefix}-{fmt}.safetensors').stat().st_size}
            for name,rows in [('prior45',known),('prior48',v.examples(v.TEST)),('fresh48',v.examples(TEST))]:
                result[f'{version}-{fmt}'][name]=v.evaluate(r,rows,cal['temperature'],cal['threshold'])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--benchmark',action='store_true');p.add_argument('--int8',action='store_true');p.add_argument('question',nargs='*');a=p.parse_args()
    if a.train:print('training rows',fit(ROOT,a.steps,a.resume))
    if a.benchmark:(ROOT/'benchmark.json').write_text(json.dumps(evaluate(),indent=2)+'\n')
    if a.question:print(v.Router(ROOT/('router-int8.safetensors' if a.int8 else 'router-fp32.safetensors')).predict(' '.join(a.question)))
