"""Verify private F58 review exports against independently pinned enrollment.
No approvals or training authorization are granted by signature verification."""
import base64,hashlib,json,pathlib,tempfile,time,subprocess
from review55 import private_file,openssl,key_der,require
from review53 import canonical
from ledger54 import filehash,hexhash
def verify_export(root,index_pin,registry_pin,packet_name,now=None):
    root=pathlib.Path(root)
    require(root.is_dir() and not root.is_symlink() and root.stat().st_mode&0o777==0o700,'private root')
    require(hexhash(index_pin) and hexhash(registry_pin),'trusted pins')
    index=private_file(root,'index.json');registry=private_file(root,'source-registry.json')
    require(filehash(index)==index_pin and filehash(registry)==registry_pin,'pin mismatch')
    ix=json.loads(index.read_text());reg=json.loads(registry.read_text())
    require(ix['schema']=='flash-private-source-review-v1','index schema')
    require(set(reg)=={'scope','index_sha256','issued','expires','keys'} and reg['scope']=='flash-source-registry-v1' and reg['index_sha256']==index_pin,'registry scope')
    now=int(time.time()) if now is None else now
    require(type(reg['issued'])==type(reg['expires'])==int and reg['issued']<=now<reg['expires'] and reg['expires']-reg['issued']<=30*86400,'registry expiry')
    keys={};fingerprints=set()
    for k in reg['keys']:
        require(set(k)=={'id','public_key','fingerprint','revoked'} and isinstance(k['id'],str) and k['id'] and k['id'] not in keys and type(k['revoked'])==bool,'registry key')
        pem=private_file(root,k['public_key']);fp=hashlib.sha256(key_der(pem)).hexdigest()
        require(fp==k['fingerprint'] and fp not in fingerprints,'key integrity')
        keys[k['id']]=(k,pem);fingerprints.add(fp)
    record=json.loads(private_file(root,packet_name).read_text())
    require(set(record)=={'payload','signature_b64'},'packet schema');p=record['payload']
    require(set(p)=={'scope','index_sha256','signer','issued','decisions','training_admission'} and p['scope']=='flash-source-review-decisions-v1' and p['index_sha256']==index_pin and p['training_admission']==0,'packet binding')
    require(p['signer'] in keys and not keys[p['signer']][0]['revoked'],'unknown or revoked signer')
    require(type(p['issued'])==int and reg['issued']<=p['issued']<=now,'issuance')
    items={r['id']:hashlib.sha256(canonical(r)).hexdigest() for r in ix['items']}
    require(len(items)==len(ix['items']),'duplicate index items')
    seen=set();counts={}
    for d in p['decisions']:
        require(set(d)=={'id','item_sha256','decision','reason'},'decision schema')
        require(d['id'] in items and d['id'] not in seen and d['item_sha256']==items[d['id']],'item binding')
        require(d['decision'] in ('accept','reject','uncertain') and isinstance(d['reason'],str) and 0<len(d['reason'].strip())<=1000,'decision reason')
        seen.add(d['id']);counts[d['decision']]=counts.get(d['decision'],0)+1
    sig=base64.b64decode(record['signature_b64'],validate=True);require(len(sig)==64,'signature')
    with tempfile.TemporaryDirectory() as td:
        a=pathlib.Path(td);(a/'msg').write_bytes(canonical(p));(a/'sig').write_bytes(sig)
        try:openssl(['pkeyutl','-verify','-pubin','-inkey',str(keys[p['signer']][1]),'-rawin','-in',str(a/'msg'),'-sigfile',str(a/'sig')])
        except subprocess.CalledProcessError:raise ValueError('invalid signature') from None
    return dict(verified_decisions=len(seen),counts=counts,pending=len(items)-len(seen),registry_pin=registry_pin,cryptographic_verification_only=True,external_identity_required=True,training_admission=0,final_evaluation_admission=0)
def authorize_real_training(*args,**kwargs):
    raise PermissionError('F59: no authentic independent source/evaluation approval')
