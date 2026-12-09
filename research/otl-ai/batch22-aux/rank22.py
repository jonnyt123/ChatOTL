"""Learned semantic-consensus rescue gate, preserving Batch21 evidence gate."""
import json,math,itertools,time,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import rank21 as prior,rank20 as p,router17 as r,semantic18 as s,retrieval19 as old
ROOT=Path(__file__).resolve().parent
FRESH=[('printing press','Printing press ink rollers should be cleaned before changing pigment.','Printing press paper guides should be aligned before feeding sheets.','what needs cleaning before a change in pigment','how should sheet feeding guides be aligned','printing press upkeep'),('canoe','Canoe paddle shafts should be examined for splinters.','Canoe flotation compartments must be sealed before launch.','what inspection identifies splinters in a paddle shaft','which compartments need sealing before launch','canoe maintenance'),('refrigerator','Refrigerator condenser coils must be cleared of dust.','Refrigerator drain tubing should be flushed to prevent blockage.','how to clear dust from condenser coils','what tubing should be flushed to prevent a blockage','refrigerator care'),('train carriage','Train carriage doors need periodic latch inspection.','Train carriage windows require intact rubber seals.','which latch needs periodic inspection','where are intact rubber seals required','train carriage upkeep'),('survey tripod','Survey tripod legs must lock securely on uneven ground.','Survey tripod head threads must be free of grit.','what needs to lock securely on uneven terrain','which threads must be free of grit','survey tripod maintenance'),('fish tank','Fish tank water filters need replacement on schedule.','Fish tank heaters must remain submerged during operation.','what filter needs periodic replacement','what must remain submerged when operating','fish tank care')]
NEG=['what are the live election results','how do quasars form','forecast a fictional share price','describe an ancient mythical creature']

def features(model,encoder,q,docs):
    top,z,n,u=prior.feature(model,q,docs); ranked=encoder.rank(q,docs);best=ranked[0][1];scores=dict((k,c) for c,k in ranked);sem=scores[top];margin=sem-max(c for c,k in ranked if k!=top)
    # Consensus, candidate semantic strength, runner-up separation, and existing evidence features.
    return top,z,n,u,np.concatenate([z,np.array([sem,margin,float(top==best),ranked[0][0],ranked[0][0]-ranked[1][0]],np.float32)])
def fit(out=ROOT):
    model=p.Ranker('fp32');enc=s.Encoder(ROOT/'semantic-fp32.safetensors');ds,queries=p.make(p.TRAIN,p.NEG);domains=[(ds,queries),({g[0]:' '.join(g[1][:3]) for g in s.GROUPS},[(q,g[0]) for g in s.GROUPS for q in g[1][3:]]+[(q,None) for q in prior.NEG])];x=[];y=[]
    for docs,rows in domains:
        for q,k in rows:
            top,z,n,u,f=features(model,enc,q,docs);x.append(f);y.append(float(top==k))
    x=np.stack(x);y=np.array(y,np.float32);w=np.zeros(x.shape[1],np.float32);b=np.zeros(1,np.float32);sw=np.where(y>0,.5/y.mean(),.5/(1-y.mean())).astype(np.float32)
    for _ in range(1000):
        err=(prior.sigmoid(x@w+b)-y)*sw/len(y);w-=.3*(x.T@err+.002*w);b-=.3*err.sum()
    r.atomic(out/'consensus-fp32.safetensors',{'weight':w,'bias':b});scale=max(float(abs(w).max())/127,1e-8);r.atomic(out/'consensus-int8.safetensors',{'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':np.array([scale],np.float32),'bias':b})

def evaluate(fmt):
    model=p.Ranker(fmt);enc=s.Encoder(ROOT/f'semantic-{fmt}.safetensors');d=load_file(str(ROOT/f'gate-{fmt}.safetensors'));w=d['weight'].astype(np.float32)*d.get('scale',1.);b=d['bias'];d=load_file(str(ROOT/f'consensus-{fmt}.safetensors'));wc=d['weight'].astype(np.float32)*d.get('scale',1.);bc=d['bias']
    docs={g[0]:g[2] for g in s.GROUPS};cal=[(g[3],g[0]) for g in s.GROUPS]+[(q,None) for q in s.NEG_CAL];c1,q1=p.make(p.CAL,prior.NEG);c2,q2=p.make(prior.CAL,prior.NEG)
    def cache(ds,queries):
        result=[]
        for q,k in queries:
            t=time.perf_counter_ns();top,z,n,u,f=features(model,enc,q,ds);result.append(dict(query=q,expected=k,top=top,prob=float(prior.sigmoid(z@w+b).item()),consensus=float(prior.sigmoid(f@wc+bc).item()),score=float(z[0]),margin=float(z[1]),semantic=float(f[-5]),semantic_margin=float(f[-4]),agree=bool(f[-3]),terms=n,distinctive=u,ms=(time.perf_counter_ns()-t)/1e6))
        return result
    calibration=cache(docs,cal)+cache(c1,q1)+cache(c2,q2)
    # Preserve the exact Batch21 selection rule, including conservative tie-breaking.
    def base(x,t,g):return x['terms']>=2 and x['distinctive']>=1 and x['prob']>=t and x['margin']>=g
    options=[]
    for t,g in itertools.product(np.linspace(.25,.99,75),[.01,.03,.05,.10,.15,.20,.25,.30]):
        kept=[x for x in calibration if base(x,t,g)];options.append((-sum(x['expected']!=x['top'] for x in kept),sum(x['expected']==x['top'] for x in kept),t,g))
    _,_,t,g=max(options)
    def rescue(x,p0,s0,m0):return x['terms']>=2 and x['agree'] and x['consensus']>=p0 and x['semantic']>=s0 and x['semantic_margin']>=m0
    options=[]
    for p0,s0,m0 in itertools.product(np.linspace(.35,1.,27),[.5,.6,.7,.8,.9,.95],[.05,.1,.2,.3,.4,.5]):
        kept=[x for x in calibration if base(x,t,g) or rescue(x,p0,s0,m0)];options.append((-sum(x['expected']!=x['top'] for x in kept),sum(x['expected']==x['top'] for x in kept),p0,s0,m0))
    _,_,p0,s0,m0=max(options)
    def score(rr):
        for x in rr:x['baseline']=x['top'] if base(x,t,g) else None;x['prediction']=x['top'] if base(x,t,g) or rescue(x,p0,s0,m0) else None
        pos=[x for x in rr if x['expected'] is not None];neg=[x for x in rr if x['expected'] is None]
        return dict(top1=sum(x['top']==x['expected'] for x in pos),baseline_correct=sum(x['baseline']==x['expected'] for x in pos),accepted_correct=sum(x['prediction']==x['expected'] for x in pos),accepted_wrong=sum(x['prediction'] is not None and x['prediction']!=x['expected'] for x in rr),positive_total=len(pos),negative_abstained=sum(x['prediction'] is None for x in neg),negative_total=len(neg),median_ms=float(np.median([x['ms'] for x in rr])),p95_ms=float(np.percentile([x['ms'] for x in rr],95)),results=rr)
    d3,q3=p.make(p.FRESH,prior.NEG);d4,q4=p.make(prior.FRESH,prior.NEG);d5,q5=p.make(FRESH,NEG);historical=[(q,g[0]) for g in s.GROUPS for q in g[4]]+[(q,None) for q in s.NEG_TEST]
    return dict(thresholds={'base_probability':float(t),'base_margin':g,'consensus':float(p0),'semantic':s0,'semantic_margin':m0},calibration=score(calibration),prior=score(cache(docs,historical)),previous_unseen=score(cache(old.NEW,old.NEW_TEST)),batch20_fresh=score(cache(d3,q3)),batch21_fresh=score(cache(d4,q4)),fresh22=score(cache(d5,q5)))
if __name__=='__main__':
    fit();report={f:evaluate(f) for f in ('fp32','int8')};(ROOT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    for f,v in report.items():print(f,{k:{a:b for a,b in x.items() if a!='results'} for k,x in v.items()})
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);fit(d)
        for n in ('consensus-fp32.safetensors','consensus-int8.safetensors'):assert (d/n).read_bytes()==(ROOT/n).read_bytes(),n
    print('Repeat fit byte-identical')
