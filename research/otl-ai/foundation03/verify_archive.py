"""Check the immutable Foundation02 archive and individually recorded members."""
import argparse, hashlib, json, zipfile
from pathlib import Path, PurePosixPath

EXPECTED={
'parent/state.safetensors':'0446d2fa11eab8be71b5f0c9e0df4a0c6c3d956133477308b6f5a496b9825e29',
'phase02/control/state.safetensors':'86e93c015b616fa17b82226622e4b3690f58a060324c4b42417a51c150234c70',
'phase02/control/fp32.safetensors':'12edff230f8596bfa54a9341f74801257a8e8e10b8dc20137b1e5f9fdae09c9b',
'phase02/control/int8.safetensors':'684737b12eba1474ae68a3c7dbd2bbc0b2e339f2210a41e9802516c7b69cacd9',
'phase02/balanced/state.safetensors':'9ef4c857f972047680cfa0b8564e907a16747cf2ca263091544d7a713df743ef',
'phase02/balanced/fp32.safetensors':'78182636b1494f54204c51569d6bf5c99a8bfe663ee40247387820198b66c8c3',
'phase02/balanced/int8.safetensors':'a7c21d840f69694a6b5b3c5dd54e7bf36a1a75226e9b22eda3788ebb1773f36d',
'phase02/packed/manifest.json':'592723a03f77edbcd5aec49bd575bf6c3b8b2c8d1688c25bfc21964341d089a9',
'phase02/tokenizer-extension.json':'566cdc01b439009cbb2645050d1317f4977ebde359b3657299a100128458f102',
'phase02/balanced.py':'f823923efff7e1c93a34197e3c0408b32d9b9ea63c610f980dc9b616a6fe9868'}
ARCHIVE_SHA='45de08218b349fb653c09f7366667630a638b55161e81dc9ce13c969e3df6a04'

def digest(stream):
    h=hashlib.sha256()
    for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def verify(path, archive_sha=ARCHIVE_SHA, expected=EXPECTED):
    with open(path,'rb') as f: actual=digest(f)
    if actual!=archive_sha: raise ValueError('archive SHA256 mismatch')
    results={}
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)): raise ValueError('duplicate ZIP member names')
        for name in names:
            p=PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or '\\' in name: raise ValueError('unsafe member path')
        for suffix,wanted in expected.items():
            matches=[n for n in names if n==suffix or n.endswith('/'+suffix)]
            if len(matches)!=1: raise ValueError('ambiguous or missing member: '+suffix)
            with z.open(matches[0]) as f: got=digest(f)
            if got!=wanted: raise ValueError('member SHA256 mismatch: '+suffix)
            results[suffix]=got
    return {'archive_sha256':actual,'verified_members':results}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');a=p.parse_args();print(json.dumps(verify(a.archive),indent=2))
