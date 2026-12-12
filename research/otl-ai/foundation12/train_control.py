"""Isolated fresh-model control: real pretraining and optimizer migration, never historical continuation."""
import argparse,ast,collections,copy,functools,hashlib,json,math,pathlib,random,re,tarfile,time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from tokenizer_mapping import build,read,OLD_SHA,NEW_SHA
PAD,BOS,SEP,EOS=256,257,258,259
CONTEXT=96
ROOT=pathlib.Path(__file__).resolve().parent.parent
def bpe_class():
    path=ROOT/'foundation01/foundation01-code.tar.xz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='3bc0b9f4a9f9e2f7175fa927e37eb5d39c379ce5140e9f76c51f08b3fe46f849'
    with tarfile.open(path,'r:xz') as z:s=z.extractfile('legacy_model.py').read().decode()
    cls=next(n for n in ast.parse(s).body if isinstance(n,ast.ClassDef) and n.name=='BPE')
    scope=globals().copy();exec(compile(ast.Module(body=[cls],type_ignores=[]),'verified-legacy-bpe','exec'),scope);return scope['BPE']
class Block(nn.Module):
    def __init__(self,d=96):
        super().__init__();self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d);self.ff=nn.Sequential(nn.Linear(d,256),nn.GELU(),nn.Linear(256,d))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.n1(x)).view(b,t,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        x=x+self.proj(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).contiguous().view(b,t,d))
        return x+self.ff(self.n2(x))
class Model(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.vocab=vocab;self.embed=nn.Embedding(vocab,96);self.pos=nn.Embedding(CONTEXT,96);self.blocks=nn.Sequential(Block(),Block());self.norm=nn.LayerNorm(96)
        self.apply(self.init)
    @staticmethod
    def init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.02)
            if getattr(m,'bias',None) is not None:nn.init.zeros_(m.bias)
    def forward(self,x):
        h=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))
        return F.linear(self.norm(self.blocks(h)),self.embed.weight)
def optimizer(m):return torch.optim.AdamW(m.parameters(),lr=0.001,betas=(.9,.95),weight_decay=.01,foreach=False)
def encode(tok,rows):
    @functools.lru_cache(maxsize=131072)
    def piece(s):return tuple(tok.encode(s))
    out=[]
    for i,r in enumerate(rows):
        ids=[BOS]+[j for p in tok.pieces(r['text']) for j in piece(p)]+[EOS]
        if i<32:
            assert ids==[BOS]+tok.encode(r['text'])+[EOS]
            assert tok.decode(ids[1:-1])==r['text']
        out.append(ids)
    return out
def batch(docs,rng):
    data=[]
    for _ in range(8):
        s=rng.choice(docs);start=rng.randrange(max(1,len(s)-CONTEXT))
        a=s[start:start+CONTEXT+1];data.append(a+[PAD]*(CONTEXT+1-len(a)))
    a=torch.tensor(data,dtype=torch.long);return a[:,:-1],a[:,1:]
def train(m,o,docs,rng,steps,tag):
    m.train();losses=[];targets=0;start=time.monotonic()
    for i in range(steps):
        x,y=batch(docs,rng);o.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x).reshape(-1,m.vocab),y.reshape(-1),ignore_index=PAD)
        assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        losses.append(float(loss.detach()));targets+=int((y!=PAD).sum())
        if (i+1)%80==0:print('TRAIN',tag,i+1,sum(losses[-80:])/80,flush=True)
    return {'steps':steps,'target_exposures':targets,'first_40_loss':sum(losses[:40])/min(40,len(losses)),'last_40_loss':sum(losses[-40:])/min(40,len(losses)),'seconds':time.monotonic()-start}
@torch.no_grad()
def evaluate(m,docs,rows):
    m.eval();chunks=[];nll=0.;count=0
    for s in docs:
        for i in range(0,len(s)-1,CONTEXT):
            a=s[i:i+CONTEXT+1];chunks.append(a+[PAD]*(CONTEXT+1-len(a)))
    for i in range(0,len(chunks),16):
        a=torch.tensor(chunks[i:i+16]);x,y=a[:,:-1],a[:,1:]
        nll+=float(F.cross_entropy(m(x).reshape(-1,m.vocab),y.reshape(-1),ignore_index=PAD,reduction='sum'));count+=int((y!=PAD).sum())
    b=sum(len(r['text'].encode()) for r in rows)
    return {'documents':len(rows),'targets':count,'nll':nll,'perplexity':math.exp(nll/count),'bits_per_utf8_byte':nll/(b*math.log(2))}
def migrate(old,oo,mapping):
    new=Model(1028);no=optimizer(new);oldp=dict(old.named_parameters());newp=dict(new.named_parameters())
    with torch.no_grad():
        for name,p in oldp.items():
            dst=newp[name]
            if name=='embed.weight':
                dst[:772].copy_(p)
                dst[772:].copy_(torch.stack([p[ids].mean(0) for ids in mapping['decompositions']]))
                assert torch.equal(dst[:772],p)
            else:dst.copy_(p);assert torch.equal(dst,p)
            state={}
            for key,value in oo.state[p].items():
                if not torch.is_tensor(value):state[key]=copy.deepcopy(value)
                elif name=='embed.weight' and value.shape==p.shape:
                    state[key]=torch.cat([value,torch.zeros_like(dst[772:])],0)
                    assert torch.equal(state[key][:772],value) and not state[key][772:].count_nonzero()
                else:state[key]=value.clone();assert torch.equal(state[key],value)
            no.state[dst]=state
    old.eval();new.eval();x=torch.tensor([[BOS,1,2,3,4,5]])
    with torch.no_grad():
        err=float((old(x)-new(x)[...,:772]).abs().max())
        assert err<1e-4,err
        a=new(torch.tensor([[BOS,10,11,12,13]]));b=new(torch.tensor([[BOS,10,11,12,99]]));assert torch.allclose(a[:,:-1],b[:,:-1],atol=1e-6,rtol=0)
    return new,no,{'old_rows_exact':772,'new_rows':256,'new_moment_rows_zero':256,'old_logits_max_abs_delta':err,'parameter_states':len(no.state),'historical_checkpoint':False}
def save_checkpoint(path,m,o,rng,steps):
    torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'sampler':rng.getstate(),'vocab':m.vocab,'steps':steps},path)
def load_checkpoint(path):
    d=torch.load(path,map_location='cpu',weights_only=True);m=Model(d['vocab']);m.load_state_dict(d['model']);o=optimizer(m);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['steps']
def state_equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(state_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(state_equal(x,y) for x,y in zip(a,b))
    return a==b
@torch.no_grad()
def generate(m,tok,prompt,sampling,seed):
    m.eval();ids=[BOS]+tok.encode(prompt);new=[];g=torch.Generator().manual_seed(seed)
    for _ in range(120):
        z=m(torch.tensor([ids[-CONTEXT:]]))[0,-1].clone();z[[PAD,BOS,SEP]]=-float('inf')
        if sampling:
            values,indices=z.topk(40);j=int(indices[torch.multinomial((values/.8).softmax(0),1,generator=g)])
        else:j=int(z.argmax())
        if j==EOS:break
        new.append(j);ids.append(j)
    text=tok.decode(new);words=re.findall(r'\w+',text.lower());grams=list(zip(words,words[1:],words[2:]))
    return {'prompt':prompt,'mode':'top40_temperature0.8' if sampling else 'greedy','seed':seed,'completion':text,'generated_tokens':len(new),'eos':j==EOS,'word_trigram_repetition':1-len(set(grams))/len(grams) if grams else None}
def quantize(m,out):
    weights={};state={}
    for k,v in m.state_dict().items():
        a=v.detach().cpu().contiguous()
        if a.ndim==2:
            scale=a.abs().amax(1,keepdim=True).clamp_min(1e-8)/127
            q=(a/scale).round().clamp(-127,127).to(torch.int8)
            weights[k+'.q']=q;weights[k+'.scale']=scale;state[k]=q.float()*scale
        else:weights[k]=a;state[k]=a
    save_file(weights,str(out));recovered=load_file(str(out));state={}
    for k in m.state_dict():
        state[k]=recovered[k+'.q'].float()*recovered[k+'.scale'] if k+'.q' in recovered else recovered[k]
    q=Model(m.vocab);q.load_state_dict(state);return q
def main():
    p=argparse.ArgumentParser();p.add_argument('corpus',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
    q=json.loads((a.corpus/'qualification.json').read_text());assert q['continuation_admitted_tokens']==0 and q['scope'].startswith('isolated fresh')
    a.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(12012);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    old=read(ROOT/'foundation11/tokenizer.json',OLD_SHA);new=read(ROOT/'foundation12/tokenizer-extension.json',NEW_SHA);mapping=build(old,new)
    BPE=bpe_class();t0,t1=BPE(old),BPE(new);assert (t0.size,t1.size)==(772,1028)
    rows={s:[json.loads(l) for l in (a.corpus/f'{s}-qualified.jsonl').read_text().splitlines()] for s in ('train','valid')}
    for s in rows:
        path=a.corpus/f'{s}-qualified.jsonl';assert hashlib.sha256(path.read_bytes()).hexdigest()==q['corpus'][s]['sha256']
    ev=rows['valid'][:128];d0=encode(t0,rows['train']);e0=encode(t0,ev);d1=encode(t1,rows['train']);e1=encode(t1,ev)
    m=Model(772);o=optimizer(m);r=random.Random(12012)
    initial=evaluate(m,e0,ev);first=train(m,o,d0,r,320,'original-vocab');after=evaluate(m,e0,ev)
    save_checkpoint(a.out/'control772-state.pt',m,o,r,320)
    m,o,migration=migrate(m,o,mapping);migrated=evaluate(m,e1,ev)
    save_checkpoint(a.out/'migration-state.pt',m,o,r,320)
    x,xo,xr,_=load_checkpoint(a.out/'migration-state.pt');y,yo,yr,_=load_checkpoint(a.out/'migration-state.pt')
    train(x,xo,d1,xr,8,'uninterrupted');train(y,yo,d1,yr,4,'interrupted-a')
    save_checkpoint(a.out/'recovery-test.pt',y,yo,yr,324);y,yo,yr,_=load_checkpoint(a.out/'recovery-test.pt');train(y,yo,d1,yr,4,'interrupted-b')
    assert state_equal(x.state_dict(),y.state_dict()) and state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    (a.out/'recovery-test.pt').unlink()
    second=train(m,o,d1,r,320,'extended-vocab');final=evaluate(m,e1,ev)
    save_checkpoint(a.out/'control1028-state.pt',m,o,r,640)
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'control1028-fp32.safetensors'))
    qm=quantize(m,a.out/'control1028-int8.safetensors');qeval=evaluate(qm,e1,ev)
    prompts=['The little rabbit found a red key.','Maya wanted to help her brother.','A small boat drifted toward an island.','The teacher opened a box of old maps.','A fox heard a strange sound in the woods.','One evening a baker forgot to close the door.']
    samples=[generate(model,t1,prompt,mode,12012+i) for model in (m,qm) for i,prompt in enumerate(prompts) for mode in (False,True)]
    report={'scope':'fresh independent control, NOT Foundation02 continuation or qualified production model','config':{'context':CONTEXT,'layers':2,'width':96,'parameters':sum(p.numel() for p in m.parameters())},'corpus':q,'tokens_in_distinct_training_documents':{'772':sum(map(len,d0)),'1028':sum(map(len,d1))},'initial':initial,'original_training':first,'original_eval':after,'migration':migration,'migrated_eval':migrated,'extended_training':second,'final_fp32':final,'int8_storage_dequantized_eval':qeval,'recovery_bit_exact':True,'actual_training_steps':640,'recovery_test_steps':16,'samples':samples,'promotion':'blocked','historical_checkpoint_recovered':False}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2));(a.out/'qualification.json').write_text(json.dumps(q,indent=2))
    files=sorted(a.out.iterdir());(a.out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in files))
    print('CONTROL_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('samples','corpus')}),flush=True)
if __name__=='__main__':main()
