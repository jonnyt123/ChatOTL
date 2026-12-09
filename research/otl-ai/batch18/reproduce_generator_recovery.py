"""Verify a 100 -> 124-step uninterrupted continuation against 100 -> 112 -> 124."""
import generator18 as g,tempfile,shutil,hashlib,json
from pathlib import Path
with tempfile.TemporaryDirectory() as aa,tempfile.TemporaryDirectory() as bb:
    a,b=Path(aa),Path(bb)
    for p in (a,b):shutil.copy2(g.ROOT/'generator-state.safetensors',p/'generator-state.safetensors')
    g.train(a,124,True);g.train(b,112,True);g.train(b,124,True)
    names=['generator-fp32.safetensors','generator-int8.safetensors','generator-state.safetensors']
    for n in names:
        assert hashlib.sha256((a/n).read_bytes()).digest()==hashlib.sha256((b/n).read_bytes()).digest(),n
        assert hashlib.sha256((a/n).read_bytes()).digest()==hashlib.sha256((g.ROOT/('resumed-'+n)).read_bytes()).digest(),n
    print('Byte-identical weights and AdamW state, all three files')
