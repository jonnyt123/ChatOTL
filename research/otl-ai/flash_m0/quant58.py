"""F58 shape-independent activation quantization with fixed calibration scale.
Native integer matmul via torch._int_mm, not dynamic quantized Linear.
CPU experimental only. Quantized weights and activations use symmetric int8.
"""
import math, torch
from torch import nn
from model import require
class FixedLinear(nn.Module):
    def __init__(self,linear,activation_scale):
        super().__init__()
        require(math.isfinite(activation_scale) and activation_scale>0,'scale')
        w=linear.weight.detach();s=w.abs().amax(1).clamp_min(1e-8)/127
        self.register_buffer('qweight',(w/s[:,None]).round().clamp(-127,127).to(torch.int8).t().contiguous())
        self.register_buffer('scale',s)
        self.register_buffer('bias',linear.bias.detach().clone() if linear.bias is not None else torch.zeros(w.shape[0]))
        self.activation_scale=float(activation_scale);self.in_features=w.shape[1];self.out_features=w.shape[0]
    def forward(self,x):
        shape=x.shape;flat=x.reshape(-1,self.in_features)
        q=(flat/self.activation_scale).round().clamp(-127,127).to(torch.int8).contiguous()
        # CPU int_mm requires compatible dimensions; pad rows only, then discard padding.
        pad=(-len(q))%8
        if pad:q=torch.cat([q,torch.zeros(pad,self.in_features,dtype=torch.int8)])
        z=torch._int_mm(q,self.qweight)[:len(flat)].float()
        return (z*(self.activation_scale*self.scale)+self.bias).reshape(*shape[:-1],self.out_features)
def selected(name,mode):
    if mode=='fixed-all':return True
    if mode=='fixed-ff' or mode=='dynamic-ff':return '.ff.' in name
    if mode=='fixed-proj' or mode=='dynamic-proj':return name.endswith('.proj')
    if mode=='fixed-qkv' or mode=='dynamic-qkv':return name.endswith('.qkv')
    raise ValueError('mode')
def convert(m,mode,calibration):
    import copy
    m=copy.deepcopy(m).eval()
    names=[n for n,x in m.named_modules() if isinstance(x,nn.Linear) and selected(n,mode)]
    if mode.startswith('dynamic'):
        require('x86' in torch.backends.quantized.supported_engines,'x86 unavailable')
        torch.backends.quantized.engine='x86'
        return torch.ao.quantization.quantize_dynamic(m,set(names),dtype=torch.qint8),len(names)
    peaks={};hooks=[]
    def hook(name):
        def capture(mod,args):peaks[name]=max(peaks.get(name,0.),float(args[0].abs().max()))
        return capture
    for n in names:hooks.append(m.get_submodule(n).register_forward_pre_hook(hook(n)))
    with torch.inference_mode():
        for x in calibration:m(x)
    for h in hooks:h.remove()
    for name in names:
        parent,attr=name.rsplit('.',1);p=m.get_submodule(parent)
        # Fixed synthetic calibration only; 25% headroom.
        setattr(p,attr,FixedLinear(getattr(p,attr),max(peaks[name]*1.25/127,1e-8)))
    return m,len(names)
