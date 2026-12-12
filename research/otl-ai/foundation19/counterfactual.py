"""Paired counterfactual narrative facts and independent checkpoint audit.
Same people, objects and lexical inventory; swap bindings, then compare
identical answer alternatives. Free answers are unconstrained neural decoding.
Synthetic diagnostic fixtures, not additional pretraining corpus."""
import argparse,copy,json,math,pathlib,random,sys
import torch
from safetensors.torch import load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation18'))
sys.path.insert(0,str(ROOT/'foundation17'))
import memory768,wide_memory,aligned,tagged
from train import Deep12,Base,Wide
from corpus17 import load
from fresh19 import fresh
from verify_models import checks
from independent_eval import free_answer,norm
rc=tagged.rc;tc=rc.tc
def cases():
    rng=random.Random(190071);out=[];seen=set()
    names=['Nora','Miles','Hazel','Felix','Jules','Mina','Ruth','Owen','Lena','Arlo','June','Milo','Eli','Faye','Zoe','Iris']
    objects=['lantern','basket','scarf','ruler','button','pencil','spoon','ribbon','shell','coin','brush','key','cup','book','bell','hat']
    places=['garden','porch','kitchen','attic','shed','hall','yard','cellar','shop','barn','library','school']
    pairs=[('open','closed'),('full','empty'),('wet','dry'),('clean','dirty'),('warm','cold'),('broken','whole')]
    while len(out)<128:
        a,b=rng.sample(names,2);u,v=rng.sample(objects,2);l,m=rng.sample(places,2);k=len(out)%4
        if k==0:
            def render(x,y):return f'{a} put a {x} in her bag. {b} put a {y} in his bag. Later they both walked home. What did {a} put in her bag?\nAnswer:'
            x,y=u,v
        elif k==1:
            def render(x,y):return f'{a} left the {u} in the {x}. {b} left the {v} in the {y}. Neither moved anything afterward. Where was the {u}?\nAnswer:'
            x,y=l,m
        elif k==2:
            def render(x,y):return f'{x} carried the {u} and {y} carried the {v}. They set them down when they arrived. Who carried the {u}?\nAnswer:'
            x,y=a,b
        else:
            x,y=rng.choice(pairs)
            def render(x,y):return f'The {u} was {x}. The {v} was {y}. {a} checked both before leaving. How was the {u}?\nAnswer:'
        p1,p2=render(x,y),render(y,x)
        if p1 in seen or p2 in seen:continue
        seen.update((p1,p2));out.append({'kind':('object','location','owner','state')[k],'a':p1,'b':p2,'answer_a':x,'answer_b':y})
    return out
@torch.no_grad()
def answer_score(m,tok,prompt,answer,tag=False):
    prefix=[tc.BOS]+tok.encode(prompt)+([tc.SEP] if tag else [])
    targets=tok.encode(' '+answer)
    ids=prefix+targets
    if len(ids)>97:return None
    z=m(torch.tensor([ids[:-1]]))[0,len(prefix)-1:]
    return float(z.log_softmax(-1).gather(-1,torch.tensor(targets)[:,None]).mean())
def assess(m,tok,rows,tag=False):
    details=[]
    for row in rows:
        a,b,x,y=(row[k] for k in ('a','b','answer_a','answer_b'))
        s=[answer_score(m,tok,p,q,tag) for p,q in ((a,x),(a,y),(b,x),(b,y))]
        if any(v is None for v in s):continue
        # Difference in differences controls lexical answer preference.
        ga=tagged.answer(m,tok,a)[0] if tag else free_answer(m,tok,a,96)
        gb=tagged.answer(m,tok,b)[0] if tag else free_answer(m,tok,b,96)
        details.append({**row,'score_ax':s[0],'score_ay':s[1],'score_bx':s[2],'score_by':s[3],'interaction_correct':s[0]-s[1]>s[2]-s[3],'both_choice_correct':s[0]>s[1] and s[3]>s[2],'generation_a':ga,'generation_b':gb,'exact_a':norm(ga)==norm(x),'exact_b':norm(gb)==norm(y)})
    assert len(details)>=120
    return {'pairs':len(details),'interaction_correct':sum(d['interaction_correct'] for d in details),'both_choice_correct':sum(d['both_choice_correct'] for d in details),'free_exact':sum(d['exact_a']+d['exact_b'] for d in details),'free_both_exact':sum(d['exact_a'] and d['exact_b'] for d in details),'cases':details}
def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(190071);torch.use_deterministic_algorithms(True)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prefix=a.inputs/'foundation13/corpus-output';ext=a.inputs/'foundation14/corpus-output';ledger=a.inputs/'foundation14/ledger-output';tail=a.inputs/'foundation16/tail-output'
    docs,manifest=load(prefix,ext,ledger,tok,tail);del docs
    fset,meta=fresh(a.out.parent/'fresh',tok);rows=cases();results={}
    specs=[('small',Base,96,336640,'model'),('deep12',Deep12,96,120640,'model'),('wide-memory',wide_memory.Memory192,192,138640,'memory'),('memory',memory768.Memory768,768,238640,'memory'),('aligned',aligned.Aligned,96,111640,'aligned')]
    for name,cls,ctx,step,stem in specs:
        root=a.inputs/'foundation18'/f'{name}-output'
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
        tc.Model=cls;tc.CONTEXT=ctx;m,o,r,s=tc.load_checkpoint(root/f'{stem}-step{step}.pt');assert s==step
        assert tc.state_equal(m.state_dict(),load_file(str(root/f'{stem}-fp32.safetensors')))
        verified=checks(root,m,o);qm=rc.verify_quant(m,root/f'{stem}-int8.safetensors')
        b=json.loads((root/'benchmark.json').read_text());assert b['recovery_bit_exact']
        tc.CONTEXT=96;fp=tc.evaluate(m,*fset);quant=tc.evaluate(qm,*fset)
        result=assess(m,tok,rows,name=='aligned')
        results[name]={'step':s,'checks':verified,'fresh_fp32':fp,'fresh_int8_dequantized':quant,'counterfactual':result,'recovery_report_passed':True}
        print('F19_VERIFIED',name,json.dumps({**results[name],'counterfactual':{k:v for k,v in result.items() if k!='cases'}}),flush=True)
    report={'corpus':manifest,'fresh_holdout':meta,'scope':'controlled synthetic same-fact binding swaps, not human-rated generation or semantic leakage clearance','results':results,'promotion':'blocked'}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(rc.digest(a.out/'benchmark.json')+'  benchmark.json\n')
if __name__=='__main__':main()
