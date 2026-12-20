"""Read-only F98 checkpoint audit using only Python standard library. Reject unknown pickle globals. Never execute torch or an optimizer."""
import zipfile,pickle,io,collections,struct,math,json,hashlib,sys
from pathlib import Path
from dataclasses import dataclass
@dataclass
class Storage:
    kind:str
    raw:bytes
@dataclass
class Tensor:
    storage:Storage
    offset:int
    shape:tuple
    strides:tuple
    def raw(self):
        n=math.prod(self.shape)
        stride=1
        for size,step in zip(reversed(self.shape),reversed(self.strides)):
            assert step==stride or size==1
            stride*=size
        width=4 if self.storage.kind=='float' else 1
        b=self.storage.raw[self.offset*width:(self.offset+n)*width]
        assert len(b)==n*width
        return b
def rebuild(storage,offset,shape,strides,requires_grad,hooks):
    return Tensor(storage,offset,shape,strides)
class Reader(pickle.Unpickler):
    def __init__(self,data,z,prefix):
        super().__init__(io.BytesIO(data));self.z=z;self.prefix=prefix
    def find_class(self,module,name):
        return {('collections','OrderedDict'):collections.OrderedDict,('torch._utils','_rebuild_tensor_v2'):rebuild,('torch','FloatStorage'):'float',('torch','ByteStorage'):'byte'}[module,name]
    def persistent_load(self,ref):
        tag,kind,key,device,size=ref
        assert tag=='storage' and device=='cpu' and kind in ('float','byte') and key.isdecimal()
        raw=self.z.read(self.prefix+'data/'+key)
        assert len(raw)==size*(4 if kind=='float' else 1)
        return Storage(kind,raw)
def read(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        pick=next(n for n in z.namelist() if n.endswith('/data.pkl'))
        prefix=pick[:-len('data.pkl')]
        assert z.read(prefix+'byteorder')==b'little'
        return Reader(z.read(pick),z,prefix).load()

def values(raw):
    return [x[0] for x in struct.iter_unpack('<f',raw)]

def safetensors(path):
    data=path.read_bytes()
    size=struct.unpack_from('<Q',data)[0]
    header=json.loads(data[8:8+size])
    out={}
    last=0
    for key,meta in sorted(header.items(),key=lambda kv:kv[1]['data_offsets'][0]):
        lo,hi=meta['data_offsets']
        assert lo==last and meta['dtype']=='F32' and hi-lo==4*math.prod(meta['shape'])
        raw=data[8+size+lo:8+size+hi]
        assert len(raw)==hi-lo and all(map(math.isfinite,values(raw)))
        out[key]=(tuple(meta['shape']),raw)
        last=hi
    assert 8+size+last==len(data)
    return out

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check(root,parent_dir=None):
    if not __debug__:
        raise RuntimeError('verification requires assertions enabled')
    assert digest(root/'SHA256SUMS')=='db564df405b552a81085f5364f31bc2d997e97b9d391ace3e4f51f44cfea3b3d'
    expected={name:h for h,name in (line.split() for line in (root/'SHA256SUMS').read_text().splitlines())}
    arms=('a_control','a_neutral','b_control','b_neutral')
    inventory={f'{arm}/{name}' for arm in arms for name in ('final.pt','resume.pt','weights.safetensors','ledger.json')}
    inventory|={'manifest.json','cpu.txt','reservation.txt','source.txt'}
    assert set(expected)==inventory
    assert all(digest(root/name)==h for name,h in expected.items())
    manifest=json.loads((root/'manifest.json').read_bytes())
    assert manifest['foundation']==98 and manifest['primary']==2400 and manifest['replay']==32
    out={}
    total=0
    parents={}
    if parent_dir is not None:
        for seed,expected_hash in {'a':'348b88be78f0edd54d13b507cd42c7cdd905bf9dfc47510ec6ead3c9641dbd46','b':'755b15ef9244ec3fd800beba823518a4e5401819f3242e1760d835f728f9dedb'}.items():
            p=parent_dir/f'foundation93-{seed}_control.safetensors'
            assert digest(p)==expected_hash
            parents[seed]=safetensors(p)
    for arm in arms:
        folder=root/arm
        ledger=json.loads((folder/'ledger.json').read_bytes())
        scope=ledger['scope']
        seed,mode=arm.split('_')
        assert scope==dict(seed=seed,mode=mode,manifest=expected['manifest.json'],plan=manifest['plans'][seed],
            source=(root/'source.txt').read_text().strip(),reservation=(root/'reservation.txt').read_text().strip())
        assert ledger['primary']==600 and ledger['replay']==8 and ledger['recovery'] is True and ledger['promotion'] is False
        assert ledger['positions']==608*7168
        losses=ledger['losses']
        assert len(losses)==608 and all(math.isfinite(x) and x>=0 for x in losses) and losses[-16:-8]==losses[-8:]
        exported=safetensors(folder/'weights.safetensors')
        checkpoints={}
        for f,step in (('final.pt',600),('resume.pt',592)):
            saved=read(folder/f)
            assert set(saved)=={'model','optimizer','step','rng','scope'}
            assert saved['step']==step and saved['scope']==scope
            assert saved['rng'].storage.kind=='byte' and len(saved['rng'].raw())>0
            model=saved['model']
            assert set(model)==set(exported) and len(model)==13
            state=saved['optimizer']['state']
            groups=saved['optimizer']['param_groups']
            assert len(groups)==1 and groups[0]['params']==list(range(13)) and groups[0]['lr']==.00012
            assert set(state)==set(range(13))
            parameters=0
            for i,(key,tensor) in enumerate(model.items()):
                raw=tensor.raw()
                assert tensor.storage.kind=='float' and tensor.shape==exported[key][0]
                assert all(map(math.isfinite,values(raw)))
                if f=='final.pt':
                    assert raw==exported[key][1]
                parameters+=math.prod(tensor.shape)
                slot=state[i]
                assert set(slot)=={'step','exp_avg','exp_avg_sq'}
                assert slot['step'].storage.kind=='float' and values(slot['step'].raw())==[float(step)]
                for moment in ('exp_avg','exp_avg_sq'):
                    v=slot[moment]
                    assert v.storage.kind=='float' and v.shape==tensor.shape
                    seq=values(v.raw())
                    assert all(map(math.isfinite,seq))
                    if moment=='exp_avg_sq':
                        assert min(seq)>=0
            assert parameters==ledger['parameters']==19364
            checkpoints[f]=dict(step=step,fp32_tensors=len(model),optimizer_states=len(state),parameters=parameters)
        if parents:
            diff=[]
            for key,(_,raw) in exported.items():
                assert parents[seed][key][0]==exported[key][0]
                diff.extend(a-b for a,b in zip(values(raw),values(parents[seed][key][1]),strict=True))
            changed=sum(x!=0 for x in diff)
            assert changed>0
            checkpoints['parent_comparison']=dict(changed_parameters=changed,delta_l2=math.sqrt(sum(x*x for x in diff)))
        total+=ledger['positions']
        out[arm]=checkpoints
    assert total==manifest['positions']==17432576
    return dict(foundation=98,hashes_verified=len(expected),checkpoint_files=8,weight_exports=4,
        fp32_checkpoint_tensors=104,optimizer_states=104,final_export_tensors=52,positions=total,
        optimizer_updates=0,parent_hashes_verified=len(parents),arms=out)

if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None),sort_keys=True,indent=2))
