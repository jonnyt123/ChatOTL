"""F78 parameter-matched blended global and unmatched evidence pooling; research only."""
import json
import pathlib
import resource
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import language76 as previous
import language71 as prior
import language75 as l
import pairs69 as p
from model import equal,require

ARMS=('context_control_a','context_blend_a','context_control_b','context_blend_b')
SEEDS={a:73031 if a.endswith('_a') else 73067 for a in ARMS}
WORK=dict(arms=list(ARMS),primary=23920,replay=80,positions=49152000,positions_per_update=2048,cpu_cap_seconds=43200)
PARENT='620152178de52387395e5750513fab2644fe4174'
def evidence_max(v,mask,valid):
    unmatched=mask & ~valid
    active=torch.where(unmatched.any(1,keepdim=True),unmatched,mask)
    return v.masked_fill(~active,-1e4).amax(1)

def blend_max(v,mask,valid):
    global_max=v.masked_fill(~mask,-1e4).amax(1)
    unmatched_max=evidence_max(v,mask,valid)
    return .5*global_max+.5*unmatched_max

class BlendNet(prior.BindingNet):
    def forward(self,ids,flags,align):
        mask=ids.ne(0).unsqueeze(-1)
        x=torch.cat((self.word(ids),flags),-1)
        h=F.gelu(self.local(x.transpose(1,2)).transpose(1,2))
        tags=self.tag(h)
        prob=tags.softmax(-1)
        other=(torch.arange(len(ids))^1)[:,None]
        j=align.clamp_min(0)
        valid=align.ge(0).unsqueeze(-1)
        partner=h[other,j]*valid
        aligned=prob[other,j]*valid
        rel=prior.relations(prob,align)
        v=F.gelu(self.compare(torch.cat((h,partner,(h-partner).abs(),prob,aligned,
                                       (prob-aligned).abs(),flags,rel),-1)))
        pooled=torch.cat(((v*mask).sum(1)/mask.sum(1),blend_max(v,mask,valid)),1)
        a,b=pooled[::2],pooled[1::2]
        r=rel.amax(1)
        z=self.shared(torch.cat((a,b,(a-b).abs(),a*b,r[::2],r[1::2]),1))
        n=self.nli(z)
        logp=torch.cat((F.logsigmoid(n[:,:1]),F.logsigmoid(-n[:,:1])+n[:,1:].log_softmax(1)),1)
        return logp,self.paraphrase(z),tags



def init(arm):
    require(arm in ARMS,'arm')
    torch.manual_seed(SEEDS[arm])
    m=BlendNet() if '_blend_' in arm else prior.BindingNet()
    require(sum(w.numel() for w in m.parameters())==329977,'capacity')
    return m,torch.optim.AdamW(m.parameters(),lr=.00085,foreach=False)

def inputs(args,pin):
    held,probe,schedules,old=previous.inputs(args,pin)
    scope=dict(old,schema='F78-blended-evidence-v1',parent=PARENT,work=WORK,seeds=SEEDS,
               objectives={'control':'F71 binding','blend':'F71 binding'},
               architecture={'control':'global mean and max','blend':'global mean plus fixed equal blend of global and unmatched-token maxima, fallback global max if fully matched'})
    return held,probe,schedules,scope

def advance(m,o,arm,batches,start,end,trace):
    m.train()
    losses=[]
    for i in range(start,end):
        rows=batches[i]
        x,t=l.batch(rows,True,True)
        require(len(rows)==8 and 2*x[0].numel()<=l.d.POSITIONS,'positions')
        trace.append(p.trace(rows))
        o.zero_grad(set_to_none=True)
        loss=prior.objective(m,rows,x,t)
        require(bool(torch.isfinite(loss)),'loss')
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        o.step()
        losses.append(float(loss.detach()))
    return losses

def restore(path,arm,step,scope):
    state=torch.load(path,map_location='cpu',weights_only=True)
    require((state['arm'],state['step'],state['scope'])==(arm,step,scope),'snapshot')
    m,o=init(arm)
    m.load_state_dict(state['model'])
    o.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng'])
    return m,o

def main(*args):
    *source,pin,out=args
    previous.controlled()
    resource.setrlimit(resource.RLIMIT_CPU,(7200,7200))
    held,probe,schedules,scope=inputs(source,pin)
    schedule=schedules['bind']
    sh=p.digest(scope)
    out=pathlib.Path(out)
    out.mkdir()
    (out/'scope.json').write_text(json.dumps(scope,indent=2))
    (out/'manifest.json').write_bytes(pathlib.Path(source[-2]).read_bytes())
    ledger=[]
    for arm in ARMS:
        start=time.process_time()
        folder=out/arm
        folder.mkdir()
        m,o=init(arm)
        cut=l.d.STEPS-l.d.REPLAY
        trace=[]
        advance(m,o,arm,schedule,0,cut,trace)
        l.old.prev.save(folder/'resume.pt',m,o,arm,cut,sh)
        a=advance(m,o,arm,schedule,cut,l.d.STEPS,trace)
        l.old.prev.save(folder/'checkpoint.pt',m,o,arm,l.d.STEPS,sh)
        rng=torch.get_rng_state()
        z,zo=restore(folder/'resume.pt',arm,cut,sh)
        b=advance(z,zo,arm,schedule,cut,l.d.STEPS,trace)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict())
                and torch.equal(rng,torch.get_rng_state()),'recovery')
        require(p.digest(trace[:l.d.STEPS])==scope['traces']['bind'] and trace[l.d.STEPS:]==trace[cut:l.d.STEPS],'trace')
        (folder/'trace.json').write_bytes(p.canonical(trace))
        save_file(m.state_dict(),str(folder/'weights.safetensors'))
        require(equal(load_file(str(folder/'weights.safetensors')),m.state_dict()),'binary')
        require(len(o.state)==len(list(m.parameters())) and all(st['step'].item()==l.d.STEPS for st in o.state.values()),'optimizer')
        panels=l.old.evaluate(m,arm,held)
        scores=l.structural(m,arm,probe)
        cpu=time.process_time()-start
        require(0<cpu<=1800,'CPU')
        report=dict(arm=arm,scope=sh,parameters=sum(x.numel() for x in m.parameters()),panels=panels,
                    probe_scores=scores,recovery_losses=[a,b],recovery_bit_exact=True,cpu=cpu,promotion=False)
        (folder/'benchmark.json').write_text(json.dumps(report,allow_nan=False))
        ledger.append(dict(arm=arm,primary_updates=5980,replay_updates=20,positions=12288000,cpu=cpu,status='complete'))
        print('F78_RESULT',arm,cpu,{k:v['exact'] for k,v in panels.items()},flush=True)
    (out/'ledger.json').write_text(json.dumps(ledger))

if __name__=='__main__':
    main(*sys.argv[1:])
