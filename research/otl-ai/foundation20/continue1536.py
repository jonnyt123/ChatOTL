"""Continue the existing 1536 adapter on all 19450 genuine long documents.
Compare identical reused-document targets; preserve <=768 exactly."""
import argparse,json,pathlib,sys
import torch
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation19'))
import memory1536 as p
from corpus20 import load
from memory2048 import compare
from fresh19 import fresh
from long_eval import long_pool
rc=p.rc;tc=p.tc
def main():
    a=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger','tail','longtail'):a.add_argument(n,type=pathlib.Path)
    a=a.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(201536);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);tc.CONTEXT=1536;tc.Model=p.Memory1536
    for l in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'memory-step241640.pt');assert start==241640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'memory-fp32.safetensors')));rc.verify_quant(m,a.parent/'memory-int8.safetensors');p.freeze(m)
    frozen={n:v.detach().clone() for n,v in m.named_parameters() if not v.requires_grad}
    moments={n:{k:v.clone() if torch.is_tensor(v) else v for k,v in o.state[p].items()} for n,p in m.named_parameters() if n in frozen}
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail,a.longtail);pool=[s for s in docs if len(s)>1536];assert len(pool)==19450
    _,_=fresh(a.out.parent/'prior',tok);very,meta=long_pool(a.out.parent/'prior',tok,1536,512)
    base=compare(m,very,(384,768,1536));short=compare(m,very,(192,384,768));tc.batch=p.batch;stages=[]
    for i,lr in enumerate((.0003,.00015,.000075),1):
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,pool,r,2000,'expanded1536');step=start+i*2000;cp=a.out/f'memory-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for n,v in m.named_parameters():
        if n in frozen:assert torch.equal(v,frozen[n]) and tc.state_equal(o.state[v],moments[n])
    assert compare(m,very,(192,384,768))==short
    final=compare(m,very,(384,768,1536))
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);p.freeze(x);p.freeze(y)
    tc.train(x,xo,pool,xr,8,'uninterrupted');tc.train(y,yo,pool,yr,4,'interrupted-a')
    tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);p.freeze(y);tc.train(y,yo,pool,yr,4,'interrupted-b');tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'memory-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'memory-int8.safetensors');rc.verify_quant(m,a.out/'memory-int8.safetensors')
    report={'corpus':manifest,'eligible_long_documents':len(pool),'parent_step':start,'selected_step':step,'updates':6000,'stages':stages,'holdout':meta,'scope':'reused F19 long-document holdout; new four matched targets per document, fixed schedule','baseline':base,'final':final,'int8':compare(qm,very,(384,768,1536)),'shorter_path_exact':True,'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'config.json').write_text((a.parent/'config.json').read_text())
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F20_1536_RESULT',json.dumps({k:v for k,v in report.items() if k!='holdout'}),flush=True)
if __name__=='__main__':main()
