"""Compare equal-budget continuation and paraphrase augmentation of Batch30."""
import json,random,hashlib,time
import torch
from safetensors.torch import load_file
import train30 as b
ROOT=b.ROOT
# Only training rows are transformed. Evaluation templates never enter training.
def augment(row):
    p,y,task=row
    if task=='addition':
        a,c=[w for w in b.tok(p) if w.isdigit()];q=f'what is the sum when you add {a} to {c}'
    elif task=='comparison':
        a,c=[w for w in b.tok(p) if w.isdigit()];q=f'give the number which is larger : {a} or {c}'
    elif task=='memory':q='remind me : '+p.replace('assistant : noted . user :','assistant : noted . user : remind me :')
    elif task=='evidence':
        left,right=p.split('question :');q=right.strip()+' ? '+left.strip()
    elif task=='planning':q='in two steps '+p
    else:q='in order : '+p
    return q,y,task
AUG=sorted(set(b.TRAIN+[augment(row) for row in b.TRAIN]));assert not set(AUG)&(set(b.TEST)|set(b.NOVEL))
# A fourth template family, independently frozen before continuation.
FRESH=[('please '+p+' ?',y,t) for p,y,t in b.NOVEL];assert not set(FRESH)&set(AUG)
def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    source=ROOT/'transformer-state.safetensors';sha=hashlib.sha256(source.read_bytes()).hexdigest();report={'base_sha256':sha,'train_original':len(b.TRAIN),'train_augmented':len(AUG),'fresh':len(FRESH),'overlap':0,'arms':{}}
    for label,rows in [('control',b.TRAIN),('augment',AUG)]:
        folder=ROOT/label;folder.mkdir(exist_ok=True);m,o,start=b.restore('transformer',source);m.train();begin=time.monotonic();oldroot=b.ROOT;oldfinger=b.FINGER
        # Fingerprint continuation dataset and exact parent bytes.
        b.FINGER=hashlib.sha256(json.dumps([oldfinger,sha,label,rows]).encode()).hexdigest();b.ROOT=folder
        def run(first,last,m,o):
            for i in range(first,last):
                r=random.Random(4000+i);x,y=b.batch([rows[r.randrange(len(rows))] for _ in range(32)]);o.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(m(x).reshape(-1,b.V),y.flatten(),ignore_index=-100);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
            return float(loss.detach())
        run(start,start+180,m,o);b.checkpoint(m,o,start+180,folder/'interrupted.safetensors');loss=run(start+180,start+200,m,o);b.checkpoint(m,o,start+200,folder/'state.safetensors');b.export(m,'transformer');original=(folder/'state.safetensors').read_bytes();m,o,at=b.restore('transformer',folder/'interrupted.safetensors');run(at,start+200,m,o);b.checkpoint(m,o,start+200,folder/'state.safetensors');assert original==(folder/'state.safetensors').read_bytes()
        arm={'steps':200,'total_steps':600,'loss':loss,'seconds':time.monotonic()-begin,'recovery_exact':True,'formats':{}}
        for fmt in ['fp32','int8']:
            m=b.load('transformer',folder/f'transformer-{fmt}.safetensors');arm['formats'][fmt]={n:b.evaluate(m,r) for n,r in [('heldout',b.TEST),('novel',b.NOVEL),('fresh',FRESH)]}
        report['arms'][label]=arm;b.ROOT=oldroot;b.FINGER=oldfinger
    assert hashlib.sha256(source.read_bytes()).hexdigest()==sha
    (ROOT/'continuation.json').write_text(json.dumps(report,indent=2))
    print({a:{f:{n:(r['correct'],r['total']) for n,r in s.items()} for f,s in v['formats'].items()} for a,v in report['arms'].items()})
if __name__=='__main__':main()
