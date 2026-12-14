"""F58 compositional synthetic learning, never a real corpus or final eval.
Three operations over disjoint ordered operand pairs. Fixed 400 updates,
plus a 20-update interrupted replay. No checkpoint selection on held-out cases.
"""
import json,pathlib,random,sys,time,hashlib,math
import torch
from model import Flash,Config,Tokenizer,collate,objective,optimizer,equal,canonical,require,EOS
from cache57 import decode
from model import BOS,USER,ASSISTANT
from safetensors.torch import save_file,load_file
STEPS=400
OPS=('join','swap','first','last')
def fixtures58():
    rows=[]
    for a in range(8):
        for b in range(8):
            split=('holdout' if (a+b)%4==0 else 'validation' if (a+b)%4==1 else 'train')
            x,y=chr(65+a),chr(65+b)
            for op,answer in zip(OPS,(x+y,y+x,x,y)):
                rows.append(dict(id=f'{a}-{b}-{op}',split=split,pair=[a,b],prompt=f'{op}:{x},{y}',answer=answer,op=op))
    require(len({r['prompt'] for r in rows})==256,'unique prompts')
    return rows
def initial():
    torch.manual_seed(58001);m=Flash(Config(261,128,4,4,384));return m,optimizer(m),random.Random(58002)
def advance(m,o,rng,rows,start,end):
    require(rows==[r for r in fixtures58() if r['split']=='train'],'exact synthetic train only')
    require(0<=start<end<=STEPS,'update cap')
    m.train();losses=[];positions=targets=eos=0
    for _ in range(start,end):
        x,y=collate([rng.choice(rows) for _ in range(8)],Tokenizer(),256)
        o.zero_grad(set_to_none=True);loss=objective(m(x),y);require(bool(torch.isfinite(loss)),'nonfinite')
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step()
        positions+=x.numel();targets+=int(y.ne(-100).sum());eos+=int(y.eq(EOS).sum());losses.append(float(loss.detach()))
    return dict(updates=end-start,positions=positions,targets=targets,eos=eos,losses=losses)
def save(p,m,o,rng,step):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),sampler=rng.getstate(),torch_rng=torch.get_rng_state(),step=step,fixture_sha256=hashlib.sha256(canonical(fixtures58())).hexdigest()),p)
def restore(p,step):
    d=torch.load(p,map_location='cpu',weights_only=True)
    require(d['step']==step and d['fixture_sha256']==hashlib.sha256(canonical(fixtures58())).hexdigest(),'checkpoint scope')
    m,o,r=initial();m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);r.setstate(d['sampler']);torch.set_rng_state(d['torch_rng'])
    return m,o,r
@torch.inference_mode()
def score(m,rows):
    t=Tokenizer();m.eval();cases=[];nll=targets=0
    for r in rows:
        x,y=collate([r],t,256);z=m(x);nll+=float(torch.nn.functional.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='sum'));targets+=int(y.ne(-100).sum())
        p=decode(m,[BOS,USER]+t.encode(r['prompt'])+[ASSISTANT],6,True)
        text=t.decode(p['ids'],errors='replace');cases.append(dict(id=r['id'],op=r['op'],expected=r['answer'],actual=text,stop=p['stop_reason'],exact=text==r['answer'] and p['stop_reason']=='eos'))
    return dict(count=len(rows),exact=sum(r['exact'] for r in cases),eos=sum(r['stop']=='eos' for r in cases),nll=nll/targets,by_op={op:sum(r['exact'] for r in cases if r['op']==op) for op in OPS},cases=cases)
def main(out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    rows=fixtures58();splits={s:[r for r in rows if r['split']==s] for s in ('train','validation','holdout')}
    m,o,r=initial();before=score(m,splits['validation']);cpu=time.process_time()
    first=advance(m,o,r,splits['train'],0,380)
    half=out/'temporary.pt';save(half,m,o,r,380)
    last=advance(m,o,r,splits['train'],380,400);save(out/'synthetic-step400.pt',m,o,r,400)
    a,ao,ar=restore(half,380);replay=advance(a,ao,ar,splits['train'],380,400);half.unlink()
    require(last==replay and equal(m.state_dict(),a.state_dict()) and equal(o.state_dict(),ao.state_dict()) and r.getstate()==ar.getstate(),'recovery')
    frozen,fo,fr=restore(out/'synthetic-step400.pt',400)
    require(equal(frozen.state_dict(),m.state_dict()) and equal(fo.state_dict(),o.state_dict()),'reload')
    save_file({k:v.detach().clone().contiguous() for k,v in frozen.state_dict().items()},str(out/'synthetic-fp32.safetensors'))
    require(equal(load_file(str(out/'synthetic-fp32.safetensors')),frozen.state_dict()),'safetensors reload')
    report=dict(scope='synthetic compositional diagnostic only; no external data or real qualification',parameters=sum(p.numel() for p in m.parameters()),splits={k:len(v) for k,v in splits.items()},
        fixture_sha256=hashlib.sha256(canonical(rows)).hexdigest(),validation_before=before,scores={k:score(frozen,v) for k,v in splits.items()},primary_updates=400,replay_updates=20,
        primary_positions=first['positions']+last['positions'],primary_targets=first['targets']+last['targets'],primary_eos=first['eos']+last['eos'],
        replay_positions=replay['positions'],replay_targets=replay['targets'],replay_eos=replay['eos'],recovery_bit_exact=True,losses=first['losses']+last['losses'],cpu_seconds=time.process_time()-cpu,training_admission=0,final_evaluation_admission=0)
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'fixtures.json').write_bytes(canonical(rows))
    print('FLASH58_LEARN',json.dumps({**{k:v for k,v in report.items() if k not in ('scores','validation_before','losses')},'scores':{k:{a:b for a,b in v.items() if a!='cases'} for k,v in report['scores'].items()}}),flush=True)
if __name__=='__main__':main(pathlib.Path(sys.argv[1]))
