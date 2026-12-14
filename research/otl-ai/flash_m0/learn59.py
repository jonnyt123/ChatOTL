"""F59 fixed-budget synthetic sequence operations. No external data.
Ordered and unordered operand groups disjoint across panels. Novel symbols,
syntax and lengths assessed separately. No selection on evaluation scores."""
import collections,hashlib,itertools,json,pathlib,random,sys,time
import torch
from safetensors.torch import save_file,load_file
from model import Flash,Config,Tokenizer,collate,objective,optimizer,equal,canonical,require,EOS,BOS,USER,ASSISTANT
from cache57 import decode
from learn58 import restore as restore58,fixtures58,score as score58
from ledger54 import filehash
STEPS=1200;REPLAY=24
PARENT='117a61614f16989baa166a022cdc1aca66fde0c5da7f0ef3b63ad8a571c52e6b'
OPS=('join','swap','first','last','swap+first','swap+last','swap+swap')
def answer(op,s):
    for k in op.split('+'):
        if k=='join':pass
        elif k=='swap':s=s[::-1]
        elif k=='first':s=s[:1]
        elif k=='last':s=s[-1:]
        else:return '?'
    return s
def fixtures():
    rng=random.Random(59001);rows=[];used=set()
    def add(panel,s,op,style):
        key=''.join(sorted(s))
        # all operations for a multiset confined to one panel
        require(key not in used,'group collision')
        used.add(key)
        for k in op:
            prompt=f'{k}:{",".join(s)}' if style==0 else f'apply {k} to {",".join(s)}' if style==1 else f'input {",".join(s)}; perform {k}'
            rows.append(dict(id=f'{panel}-{len(rows)}',split=panel,group=key,op=k,prompt=prompt,answer=answer(k,s),symbols=s))
    for panel,alphabet,lengths,count,style in [('train','ABCDEFGH',(3,4),180,0),('validation','ABCDEFGH',(3,4),40,0),('new_combinations','ABCDEFGH',(3,4),40,0),('new_symbols','IJKLMNOP',(3,4),40,0),('new_wording','ABCDEFGH',(3,4),40,2),('longer','ABCDEFGH',(5,6),40,0)]:
        pool=[''.join(x) for n in lengths for x in itertools.combinations_with_replacement(alphabet,n) if ''.join(x) not in used]
        rng.shuffle(pool);require(len(pool)>=count,'pool')
        for j,k in enumerate(pool[:count]):
            s=list(k);rng.shuffle(s);s=''.join(s)
            add(panel,s,OPS if panel!='train' else (OPS[j%len(OPS)],OPS[(j+3)%len(OPS)]),j%2 if panel=='train' else style)
    # Invalid operators with disjoint request families; explicit abstention target.
    for panel,ops in [('train',('invent','unknown')),('abstention',('multiply','translate','rotate','guess'))]:
        for i in range(32):
            s=''.join(rng.choices('ABCDEFGH' if panel=='train' else 'IJKLMNOP',k=3))
            k=ops[i%len(ops)];p=f'{k}:{",".join(s)};id={i}'
            rows.append(dict(id=f'{panel}-invalid-{i}',split=panel,group=f'invalid-{panel}-{i}',op=k,prompt=p,answer='?',symbols=s))
    require(len({r['prompt'] for r in rows})==len(rows),'duplicate prompts')
    groups={}
    for r in rows:require(groups.setdefault(r['group'],r['split'])==r['split'],'group leakage')
    require(not ({r['prompt'] for r in rows if r['split']=='train'} & {r['prompt'] for r in fixtures58()}),'F58 contamination')
    return rows
def scope():return hashlib.sha256(canonical(fixtures())).hexdigest()
def init(mode,parent):
    if mode=='continue':
        require(filehash(parent)==PARENT,'parent hash')
        m,o,_=restore58(parent,400)
    else:
        require(mode=='fresh','mode');torch.manual_seed(59002);m=Flash(Config(261,128,4,4,384));o=optimizer(m)
    return m,o,random.Random(59003)
def advance(m,o,rng,rows,start,end):
    require(rows==[r for r in fixtures() if r['split']=='train'],'fixed synthetic train')
    require(0<=start<end<=STEPS,'cap')
    counts=collections.Counter();losses=[];m.train();tok=Tokenizer()
    for _ in range(start,end):
        x,y=collate([rng.choice(rows) for _ in range(8)],tok,256)
        o.zero_grad(set_to_none=True);loss=objective(m(x),y);require(bool(torch.isfinite(loss)),'loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step()
        counts.update(positions=x.numel(),targets=int(y.ne(-100).sum()),eos=int(y.eq(EOS).sum()))
        losses.append(float(loss.detach()))
    return dict(updates=end-start,**counts,losses=losses)
def save(p,m,o,r,step,mode):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=r.getstate(),torch_rng=torch.get_rng_state(),step=step,mode=mode,scope=scope()),p)
def load(p,step,mode,parent):
    d=torch.load(p,weights_only=True,map_location='cpu');require(d['step']==step and d['mode']==mode and d['scope']==scope(),'checkpoint scope')
    m,o,r=init(mode,parent);m.load_state_dict(d['model']);o.load_state_dict(d['optimizer']);r.setstate(d['rng']);torch.set_rng_state(d['torch_rng'])
    return m,o,r
@torch.inference_mode()
def score(m,rows):
    tok=Tokenizer();m.eval();cases=[];nll=0.;targets=0
    for r in rows:
        x,y=collate([r],tok,256);z=m(x)
        nll+=float(torch.nn.functional.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='sum'));targets+=int(y.ne(-100).sum())
        d=decode(m,[BOS,USER]+tok.encode(r['prompt'])+[ASSISTANT],12,True)
        s=tok.decode(d['ids'],errors='replace');valid=s=='?' or bool(s) and all(c in 'ABCDEFGHIJKLMNOP' for c in s) and len(s)<=6
        cases.append(dict(id=r['id'],expected=r['answer'],actual=s,stop=d['stop_reason'],exact=s==r['answer'] and d['stop_reason']=='eos',malformed=not valid,abstained=s=='?'))
    return dict(count=len(rows),exact=sum(c['exact'] for c in cases),eos=sum(c['stop']=='eos' for c in cases),malformed=sum(c['malformed'] for c in cases),abstained=sum(c['abstained'] for c in cases),nll=nll/targets,cases=cases)
def evaluate(m):
    rows=fixtures();return {s:score(m,[r for r in rows if r['split']==s]) for s in sorted({r['split'] for r in rows})}
def main(parent,out,mode):
    parent=pathlib.Path(parent);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    require(filehash(parent)==PARENT,'parent hash')
    cpu=time.process_time();rows=[r for r in fixtures() if r['split']=='train']
    m,o,r=init('continue' if mode=='frozen' else mode,parent)
    if mode=='frozen':
        report=dict(mode=mode,primary_updates=0,replay_updates=0,scores=evaluate(m),f58=score58(m,[r for r in fixtures58() if r['split']=='holdout']))
    else:
        a=advance(m,o,r,rows,0,STEPS-REPLAY);save(out/'half.pt',m,o,r,STEPS-REPLAY,mode)
        b=advance(m,o,r,rows,STEPS-REPLAY,STEPS);save(out/'checkpoint.pt',m,o,r,STEPS,mode)
        z,zo,zr=load(out/'half.pt',STEPS-REPLAY,mode,parent);c=advance(z,zo,zr,rows,STEPS-REPLAY,STEPS);(out/'half.pt').unlink()
        require(b==c and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict()) and r.getstate()==zr.getstate(),'recovery')
        z,zo,zr=load(out/'checkpoint.pt',STEPS,mode,parent);require(equal(z.state_dict(),m.state_dict()) and equal(zo.state_dict(),o.state_dict()),'reload')
        save_file({k:v.detach().contiguous().clone() for k,v in z.state_dict().items()},str(out/'weights.safetensors'))
        require(equal(load_file(str(out/'weights.safetensors')),z.state_dict()),'weights reload')
        report=dict(mode=mode,primary_updates=STEPS,replay_updates=REPLAY,primary={k:a[k]+b[k] for k in ('positions','targets','eos')},replay={k:c[k] for k in ('positions','targets','eos')},
            losses=a['losses']+b['losses'],recovery_bit_exact=True,scores=evaluate(z),f58=score58(z,[r for r in fixtures58() if r['split']=='holdout']))
    report.update(fixture_sha256=scope(),parent_sha256=PARENT,cpu_seconds=time.process_time()-cpu,training_admission=0,final_evaluation_admission=0)
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'fixtures.json').write_bytes(canonical(fixtures()))
    print('FLASH59_LEARN',json.dumps({k:v for k,v in report.items() if k not in ('scores','f58','losses')}|{'scores':{s:{k:v for k,v in a.items() if k!='cases'} for s,a in report['scores'].items()},'f58_exact':report['f58']['exact']}),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
