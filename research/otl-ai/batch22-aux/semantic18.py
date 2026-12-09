"""Small supervised semantic projection. Synthetic domain experiment, not general embeddings."""
import argparse, json, hashlib, math, time
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import router17 as v
import hybrid as h
import hybrid_v16 as lexical
ROOT=Path(__file__).resolve().parent
# Train phrases, corpus documents and calibration/test paraphrases are distinct.
# Labels are semantic families, not document identifiers. All experiments are synthetic.
GROUPS=[
('payment',['pay the outstanding bill','settle an amount owed','clear the unpaid balance','remit the funds','complete a monetary transfer','make a payment'],'Invoices remain open until the customer has remitted the outstanding balance.','settling money that is owed',['how do I clear an unpaid bill','where is the rule for remitting funds']),
('repair',['fix a faulty component','restore damaged equipment','mend a broken device','repair a malfunctioning machine','replace worn parts','service defective hardware'],'Defective hardware should be serviced before it is returned to operation.','repairing equipment faults',['what is the instruction for fixing a malfunction','find the notes on mending broken equipment']),
('travel',['board the departing train','catch public transit','get to the station','take a passenger journey','ride the shuttle','travel by railway'],'Passengers should arrive at the railway station before scheduled boarding.','catching the scheduled train',['where do passengers get on for their journey','find the instruction about riding the train']),
('security',['protect an account with a secret','verify user identity','authenticate access credentials','prevent unauthorized entry','confirm the sign in','secure the login'],'Access is permitted only after successful authentication of the account holder.','confirming the account identity',['where is the rule on verifying login credentials','what prevents unauthorized account entry']),
('storage',['put items away in a container','keep supplies in a cupboard','store materials safely','preserve goods on shelves','warehouse inventory','retain packaged supplies'],'Materials should be retained in labeled containers on suitable shelving.','keeping materials in storage',['find the guidance for putting supplies away','what is the instruction for preserving packaged goods']),
('weather',['measure rain falling from clouds','record precipitation','observe atmospheric rainfall','track rain accumulation','monitor a rain gauge','measure wet weather'],'Accumulated precipitation is recorded at the end of each observation period.','tracking the amount of rain',['where is the record of rainfall measurement','how do we observe falling rain']),
('medical',['arrange a doctor visit','receive healthcare treatment','consult a clinician','attend a medical examination','seek clinical care','visit a physician'],'A clinician assesses symptoms during a scheduled examination.','visiting a medical practitioner',['what happens during a physician consultation','find the note about receiving clinical care']),
('food',['prepare a meal in the kitchen','cook ingredients together','bake food in an oven','make a dish for dinner','heat the recipe','prepare food for eating'],'Recipe ingredients are combined and heated until the dish is thoroughly cooked.','preparing a cooked meal',['find the instruction for making dinner','what does it say about heating ingredients']),
('education',['learn a lesson from a teacher','study an academic subject','attend a classroom session','complete school coursework','practice an educational exercise','receive teaching'],'Students complete coursework and exercises as assigned by their instructor.','studying a school lesson',['find the guidance on classroom learning','what do pupils do to practice the subject']),
('shipping',['send a parcel to a recipient','deliver a package','dispatch freight','ship goods to an address','track a courier delivery','transport a consignment'],'Freight is dispatched to the specified address with a tracking reference.','dispatching a shipment',['where is the guidance on courier parcels','find the note about delivering a consignment']),
('music',['practice an instrument in time','play a musical melody','keep a steady beat','rehearse a song','follow a metronome','perform rhythmic exercises'],'The metronome provides a regular pulse during instrumental practice.','keeping time while playing music',['what is the guidance for rhythmic rehearsal','find the note about practicing a tune']),
('plants',['water the young seedlings','cultivate plants in soil','grow garden vegetables','irrigate the roots','care for a sprouting plant','maintain garden moisture'],'Seedlings need consistent moisture and suitable growing conditions.','watering a garden plant',['where is the guidance on cultivating vegetables','what does it say about irrigating sprouts'])]
NEG_CAL=['identify a black hole mass','compare political election results','describe a fictional dragon','predict the next lottery number','who invented the internet','explain a legal court appeal']
NEG_TEST=['what is a lunar eclipse','identify the largest planet','find evidence about a mythical unicorn','what was the score of the hockey game','locate a stock market forecast','how do volcanoes erupt','where is the record of dinosaur fossils','what is the capital of Norway','find a chess opening','how does a submarine navigate','describe a chemical isotope','what is an ancient pyramid']
def fit(out=ROOT):
    rows=[(s,i) for i,(_,train,_,_,_) in enumerate(GROUPS) for s in train];x=np.stack([v.feat(s) for s,i in rows]);y=np.eye(len(GROUPS),dtype=np.float32)[[i for s,i in rows]]
    # Solve regularized least squares in the dual (training examples) space.
    w=(x.T@np.linalg.solve(x@x.T+np.eye(len(x),dtype=np.float32)*.18,y)).astype(np.float32)
    scale=np.maximum(abs(w).max(0)/127,1e-8).astype(np.float32);v.atomic(out/'semantic-fp32.safetensors',{'weight':w});v.atomic(out/'semantic-int8.safetensors',{'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':scale})
class Encoder:
    def __init__(self,path):
        d=load_file(str(path));self.w=d['weight'].astype(np.float32)
        if 'scale' in d:self.w*=d['scale']
    def encode(self,s):
        z=v.feat(s)@self.w;return z/max(float(np.linalg.norm(z)),1e-8)
    def rank(self,s,docs):
        q=self.encode(s);return sorted([(float(q@self.encode(text)),key) for key,text in docs.items()],key=lambda x:(-x[0],x[1]))
def scores(r,s,docs):
    rows=r.rank(s,docs);return rows[0][1],rows[0][0],rows[0][0]-rows[1][0]
def evaluate(path):
    r=Encoder(path);docs={g[0]:g[2] for g in GROUPS};cal=[(g[3],g[0]) for g in GROUPS]+[(s,None) for s in NEG_CAL];test=[(s,g[0]) for g in GROUPS for s in g[4]]+[(s,None) for s in NEG_TEST];train={v.norm(s) for g in GROUPS for s in g[1]};assert not train&{v.norm(s) for s,k in cal+test};assert not train&{v.norm(s) for s in docs.values()}
    calibration=[]
    for threshold in [.25,.4,.55,.7,.8,.9]:
        for margin in [.0,.05,.1,.2,.3]:
            pred=[(k,p if c>=threshold and m>=margin else None) for s,k in cal for p,c,m in [scores(r,s,docs)]];correct=sum(k==p for k,p in pred);fp=sum(k is None and p is not None for k,p in pred);tp=sum(k is not None and k==p for k,p in pred);calibration.append((correct,-fp,tp,threshold,margin))
    best=max(calibration);_,_,_,threshold,margin=best
    results=[]
    for s,k in test:
        t=time.perf_counter_ns();p,c,m=scores(r,s,docs);lat=(time.perf_counter_ns()-t)/1e6;accepted=p if c>=threshold and m>=margin else None;old=lexical.retrieve(s,docs);old=old[0] if old else None;results.append({'query':s,'expected':k,'nearest':p,'predicted':accepted,'lexical':old,'score':c,'margin':m,'latency_ms':lat})
    positives=[x for x in results if x['expected'] is not None];negatives=[x for x in results if x['expected'] is None]
    return {'calibration_correct':best[0],'calibration_total':len(cal),'threshold':threshold,'margin':margin,'top1':sum(x['nearest']==x['expected'] for x in positives),'positive_total':len(positives),'selective_correct':sum(x['predicted']==x['expected'] for x in positives),'negative_abstained':sum(x['predicted'] is None for x in negatives),'negative_total':len(negatives),'lexical_correct':sum(x['lexical']==x['expected'] for x in positives),'lexical_abstained':sum(x['lexical'] is None for x in negatives),'median_ms':float(np.median([x['latency_ms'] for x in results])),'p95_ms':float(np.percentile([x['latency_ms'] for x in results],95)),'weight_bytes':path.stat().st_size,'results':results}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');p.add_argument('--benchmark',action='store_true');a=p.parse_args()
    if a.train:fit()
    if a.benchmark:(ROOT/'semantic-benchmark.json').write_text(json.dumps({fmt:evaluate(ROOT/f'semantic-{fmt}.safetensors') for fmt in ('fp32','int8')},indent=2)+'\n')
