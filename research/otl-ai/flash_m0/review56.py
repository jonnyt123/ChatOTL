"""F56 private per-item signed review bundles. No live enrollment or admission.
Caller must pin registry AND revocation evidence out of band.
"""
import base64,hashlib,json,pathlib,subprocess,tempfile,time
from review55 import verify as verify_scope,private_file,openssl,require
from review53 import canonical,sha
from ledger54 import filehash,hexhash

def verify_items(root,registry_pin,revocation_pin,expected,now=None):
    root=pathlib.Path(root);now=int(time.time()) if now is None else now
    report=verify_scope(root,registry_pin,expected,now)
    require(hexhash(revocation_pin),'trusted revocation pin required')
    rp=private_file(root,'revocations.json');require(filehash(rp)==revocation_pin,'revocation pin mismatch')
    rev=json.loads(rp.read_text())
    require(set(rev)=={'registry_sha256','issued','expires','revoked_fingerprints'} and rev['registry_sha256']==registry_pin,'revocation scope')
    require(type(rev['issued'])==type(rev['expires'])==int and rev['issued']<=now<rev['expires'] and 0<rev['expires']-rev['issued']<=86400,'stale revocation state')
    require(isinstance(rev['revoked_fingerprints'],list) and all(hexhash(x) for x in rev['revoked_fingerprints']),'revocation fingerprints')
    reg=json.loads(private_file(root,'registry.json').read_text());keys={k['id']:k for k in reg['keys']}
    panel=json.loads(private_file(root,'panel.json').read_text());require(sha(panel)==expected['panel_sha256'],'panel changed')
    scopes=json.loads(private_file(root,'attestations.json').read_text());signers={r['payload']['signer'] for r in scopes}
    require(not any(keys[s]['fingerprint'] in rev['revoked_fingerprints'] for s in signers),'revoked signer')
    items={r['id']:sha(r) for r in panel};approved={i:set() for i in items};seen=set()
    records=json.loads(private_file(root,'item-reviews.json').read_text())
    for record in records:
        require(set(record)=={'payload','signature_b64'},'bundle schema')
        p=record['payload'];require(set(p)=={'scope','signer','bindings','registry_sha256','revocation_sha256','issued','expires','decisions'},'payload schema')
        require(p['scope']=='flash-item-review-v1' and p['bindings']==expected and p['registry_sha256']==registry_pin and p['revocation_sha256']==revocation_pin,'bundle scope mismatch')
        s=p['signer'];require(s in signers and s not in seen and keys[s]['role']=='evaluation','untrusted or repeated item reviewer')
        require(type(p['issued'])==type(p['expires'])==int and p['issued']<=now<p['expires'] and 0<p['expires']-p['issued']<=30*86400,'expired bundle')
        require(isinstance(p['decisions'],list) and len(p['decisions'])==len(items),'incomplete item review')
        done=set()
        for d in p['decisions']:
            require(set(d)=={'id','item_sha256','approved','reason'},'decision schema')
            i=d['id'];require(i in items and i not in done and d['item_sha256']==items[i] and d['approved'] is True and isinstance(d['reason'],str) and bool(d['reason'].strip()),'missing, rejected or altered item')
            done.add(i)
        sig=base64.b64decode(record['signature_b64'],validate=True);require(len(sig)==64,'signature length')
        with tempfile.TemporaryDirectory() as td:
            d=pathlib.Path(td);(d/'message').write_bytes(canonical(p));(d/'sig').write_bytes(sig)
            try:openssl(['pkeyutl','-verify','-pubin','-inkey',str(private_file(root,keys[s]['public_key'])),'-rawin','-in',str(d/'message'),'-sigfile',str(d/'sig')])
            except subprocess.CalledProcessError:raise ValueError('invalid item signature') from None
        for i in done:approved[i].add(s)
        seen.add(s)
    require(all(len(v)>=2 for v in approved.values()),'two signed reviews per item required')
    return {**report,'item_review_signers':len(seen),'item_decisions':sum(map(len,approved.values())),
        'revocation_sha256':revocation_pin,'external_identity_enrollment_required':True,'training_admission':0,'final_evaluation_admission':0}
def authorize_real_training(*args,**kwargs):
    raise PermissionError('F56: real trust enrollment, rights, independent review and aggregate real executor absent')
if __name__=='__main__':authorize_real_training()
