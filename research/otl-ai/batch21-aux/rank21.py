"""Learned evidence-specific abstention head over preserved Batch 20 ranker."""
import json,math,itertools,time,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import rank20 as p,router17 as r,semantic18 as s,retrieval19 as old
ROOT=Path(__file__).resolve().parent
# Separate calibration and final domains; no prior test examples used for fitting or thresholds.
CAL=[('snow blower','Snow blower drive belts should be inspected for cracks.','Snow blower fuel should be drained before seasonal storage.','which belt inspection checks for cracks','how to drain fuel before storing a snow blower','snow blower upkeep'),('parking garage','Parking garage barriers are serviced every month.','Parking garage ventilation fans remove exhaust fumes.','when should the vehicle barriers be serviced','what removes exhaust fumes from the garage','parking garage information'),('coffee machine','Coffee machine water filters should be replaced after the recommended volume.','Coffee machine steam wands should be cleaned after each use.','when to replace the coffee water filter','how often to clean the steam wand','coffee machine care'),('sewing machine','Sewing machine needles should be changed when bent.','Sewing machine bobbins must be wound evenly.','what should happen to a bent needle','how to wind the bobbin','sewing machine maintenance')]
FRESH=[('wind turbine','Wind turbine blade edges are inspected for erosion.','Wind turbine gearbox oil is sampled during scheduled service.','where is the procedure on blade erosion','when should a gearbox oil sample be taken','wind turbine inspection'),('swimming dock','Swimming dock ladders must remain clear of algae.','Swimming dock anchoring chains should be inspected for corrosion.','how to remove algae from the ladder','what should be inspected for corrosion on the anchoring chains','swimming dock care'),('mailroom','Mailroom outgoing parcels must carry a routing label.','Mailroom incoming letters are sorted by department.','what label is needed to route outbound parcels','how are received letters sorted','mailroom procedure'),('glass furnace','Glass furnace temperature sensors are calibrated quarterly.','Glass furnace exhaust dampers must remain unobstructed.','when to calibrate the temperature sensors','what furnace dampers should remain unobstructed','glass furnace maintenance'),('beverage cooler','Beverage cooler door gaskets should seal without gaps.','Beverage cooler shelves must be cleaned with food safe detergent.','where to inspect door gasket gaps','what cleaning agent is suitable for the shelves','beverage cooler care'),('trail bridge','Trail bridge railings are inspected for loose fasteners.','Trail bridge timber decking must be checked for rot.','which railing inspection finds loose fasteners','what part should be checked for decaying wood','trail bridge inspection')]
NEG=['what is a distant galaxy made of','who won a fictional chess championship','predict a lottery result','tell me the live price of a rare jewel']
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-30,30)))
def feature(model,q,docs):
    if len(docs)<2:raise ValueError('need at least two candidate documents')
    top,score,margin=model.rank(q,docs);a=sorted(p.tokens(q));dt={k:sorted(p.tokens(t)) for k,t in docs.items()};n=len(a)
    aligned=np.array([[max((p.fuzzy(t,u) for u in dt[k]),default=0.) for t in a] for k in docs],np.float32)
    idx=list(docs).index(top);own=aligned[idx];other=np.max(np.delete(aligned,idx,axis=0),axis=0);distinct=(own>=.66)&(other<.66);uni=int(distinct.sum());shared=(own>=.66)&(other>=.66)
    z=np.array([score,margin,min(n,8)/8,min(uni,4)/4,uni/max(n,1),float(own.mean()) if n else 0.,float((own-other).clip(0,1).sum())/max(n,1),float(shared.sum())/max(n,1),float((own>=.66).sum())/max(n,1)],np.float32)
    return top,z,n,uni

def rows(model,docs,queries):return [(q,k,*feature(model,q,docs)) for q,k in queries]
def fit(out=ROOT):
    model=p.Ranker('fp32');docs,qs=p.make(p.TRAIN,p.NEG);rr=rows(model,docs,qs);docs={g[0]:' '.join(g[1][:3]) for g in s.GROUPS};rr+=rows(model,docs,[(q,g[0]) for g in s.GROUPS for q in g[1][3:]]+[(q,None) for q in NEG]);x=np.stack([z for q,k,top,z,n,u in rr]);y=np.array([k==top for q,k,top,z,n,u in rr],np.float32);w=np.zeros(x.shape[1],np.float32);b=np.zeros(1,np.float32);sw=np.where(y>0,.5/y.mean(),.5/(1-y.mean())).astype(np.float32)
    for _ in range(1000):
        e=(sigmoid(x@w+b)-y)*sw/len(y);w-=.3*(x.T@e+.002*w);b-=.3*e.sum()
    r.atomic(out/'gate-fp32.safetensors',{'weight':w,'bias':b});scale=max(float(abs(w).max())/127,1e-8);r.atomic(out/'gate-int8.safetensors',{'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':np.array([scale],np.float32),'bias':b})
def evaluate(fmt):
    m=p.Ranker(fmt);w=load_file(str(ROOT/f'gate-{fmt}.safetensors'));weight=w['weight'].astype(np.float32)*w.get('scale',1.);bias=w['bias'];docs={g[0]:g[2] for g in s.GROUPS};cal=[(g[3],g[0]) for g in s.GROUPS]+[(q,None) for q in s.NEG_CAL];c1,q1=p.make(p.CAL,NEG);c2,q2=p.make(CAL,NEG);fresh,qs=p.make(FRESH,NEG);prior=[(q,g[0]) for g in s.GROUPS for q in g[4]]+[(q,None) for q in s.NEG_TEST];d3,q3=p.make(p.FRESH,NEG)
    def cache(ds,queries):
        result=[]
        for q,k in queries:
            t=time.perf_counter_ns();top,z,n,u=feature(m,q,ds);prob=float(sigmoid(z@weight+bias).item());result.append(dict(query=q,expected=k,top=top,prob=prob,score=float(z[0]),margin=float(z[1]),query_terms=n,distinctive=u,ms=(time.perf_counter_ns()-t)/1e6))
        return result
    calibration=cache(docs,cal)+cache(c1,q1)+cache(c2,q2)
    # Explicit minimum evidence guard. Threshold chosen only on calibration.
    def accept(x,t,g):return x['query_terms']>=2 and x['distinctive']>=1 and x['prob']>=t and x['margin']>=g
    options=[]
    for t,g in itertools.product(np.linspace(.25,.99,75),[.01,.03,.05,.10,.15,.20,.25,.30]):
        kept=[x for x in calibration if accept(x,t,g)];bad=sum(x['expected']!=x['top'] for x in kept);good=sum(x['expected']==x['top'] for x in kept);options.append((-bad,good,t,g))
    _,_,t,g=max(options)
    def score(rr):
        for x in rr:x['prediction']=x['top'] if accept(x,t,g) else None
        pos=[x for x in rr if x['expected'] is not None];neg=[x for x in rr if x['expected'] is None]
        return dict(top1=sum(x['top']==x['expected'] for x in pos),accepted_correct=sum(x['prediction']==x['expected'] for x in pos),accepted_wrong=sum(x['prediction'] is not None and x['prediction']!=x['expected'] for x in rr),positive_total=len(pos),negative_abstained=sum(x['prediction'] is None for x in neg),negative_total=len(neg),median_ms=float(np.median([x['ms'] for x in rr])),p95_ms=float(np.percentile([x['ms'] for x in rr],95)),results=rr)
    return dict(threshold=float(t),margin=g,calibration=score(calibration),prior=score(cache(docs,prior)),previous_unseen=score(cache(old.NEW,old.NEW_TEST)),batch20_fresh=score(cache(d3,q3)),fresh21=score(cache(fresh,qs)))
if __name__=='__main__':
    fit();report={f:evaluate(f) for f in ('fp32','int8')};(ROOT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    for f,v in report.items():print(f,{k:{a:b for a,b in x.items() if a!='results'} for k,x in v.items() if isinstance(x,dict)})
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);fit(d)
        for n in ('gate-fp32.safetensors','gate-int8.safetensors'):assert (d/n).read_bytes()==(ROOT/n).read_bytes(),n
    print('Repeat fit byte-identical')
