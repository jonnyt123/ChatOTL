"""Private review verification prototype. No live trust registry or admission.
OpenSSL Ed25519 signatures cover canonical scope-bound attestations.
"""
import hashlib,json,pathlib,os,stat,subprocess,tempfile,time,re,base64
from review53 import validate_submission,sha,canonical
from ledger54 import hexhash,filehash
def require(c,m):
    if not c:raise ValueError(m)
def openssl(args,data=None):
    return subprocess.run(['openssl',*args],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=10).stdout
def key_der(p):
    # Require canonical Ed25519 SubjectPublicKeyInfo (OID 1.3.101.112).
    der=openssl(['pkey','-pubin','-in',str(p),'-outform','DER'])
    require(len(der)==44 and der[:12]==bytes.fromhex('302a300506032b6570032100'),'Ed25519 key required')
    return der
def private_file(root,name):
    require(pathlib.Path(name).name==name,'unsafe path')
    p=root/name
    require(p.is_file() and not p.is_symlink() and p.stat().st_uid==os.getuid() and stat.S_IMODE(p.stat().st_mode)==0o600,'private regular file required')
    return p
def verify(root,registry_sha,expected,now=None):
    """Verify private files against caller-pinned registry and exact scope.
    Caller must establish identity, independence, content review, and external trust.
    No successful result admits data or starts training.
    """
    root=pathlib.Path(root);require(root.is_dir() and not root.is_symlink() and root.stat().st_uid==os.getuid() and stat.S_IMODE(root.stat().st_mode)==0o700,'private directory required')
    require(hexhash(registry_sha),'pinned registry hash required')
    regpath=private_file(root,'registry.json');require(filehash(regpath)==registry_sha,'registry mismatch')
    reg=json.loads(regpath.read_text());require(set(reg)=={'scope','keys'} and reg['scope']=='flash-review-v1','registry schema')
    scope_fields={'dataset_sha256','survivor_ids_sha256','panel_sha256','charter_sha256','execution_sha256'}
    require(set(expected)==scope_fields and all(hexhash(v) for v in expected.values()),'scope hashes')
    panel=json.loads(private_file(root,'panel.json').read_text());p=validate_submission(panel)
    require(p['submission_sha256']==expected['panel_sha256'],'panel mismatch')
    authors={r['author_id'] for r in panel};keys={};fingerprints=set()
    for k in reg['keys']:
        require(set(k)=={'id','role','public_key','fingerprint'} and k['role'] in ('evaluation','source','owner'),'key schema')
        require(isinstance(k['id'],str) and k['id'] and k['id'] not in keys and k['id'] not in authors,'identity collision')
        pem=private_file(root,k['public_key']);der=key_der(pem);fp=hashlib.sha256(der).hexdigest()
        require(fp==k['fingerprint'] and fp not in fingerprints,'key collision or mismatch')
        keys[k['id']]=(k,pem);fingerprints.add(fp)
    records=json.loads(private_file(root,'attestations.json').read_text());seen=set();roles=[]
    now=int(time.time()) if now is None else now
    for r in records:
        require(set(r)=={'payload','signature_b64'},'attestation schema')
        a=r['payload'];require(set(a)=={'scope','signer','role','decision','issued','expires','bindings'},'payload schema')
        require(a['scope']=='flash-review-v1' and a['bindings']==expected and a['decision']=='approve','approval mismatch')
        require(type(a['issued'])==type(a['expires'])==int and a['issued']<=now<a['expires'] and 0<a['expires']-a['issued']<=30*86400,'expired or invalid time')
        require(a['signer'] in keys and a['signer'] not in seen,'untrusted or repeated signer')
        k,pem=keys[a['signer']];require(a['role']==k['role'],'role mismatch')
        sig=base64.b64decode(r['signature_b64'],validate=True);require(len(sig)==64,'signature length')
        with tempfile.TemporaryDirectory() as td:
            d=pathlib.Path(td);(d/'message').write_bytes(canonical(a));(d/'sig').write_bytes(sig)
            try:openssl(['pkeyutl','-verify','-pubin','-inkey',str(pem),'-rawin','-in',str(d/'message'),'-sigfile',str(d/'sig')])
            except subprocess.CalledProcessError:raise ValueError('invalid signature') from None
        seen.add(a['signer']);roles.append(a['role'])
    require(roles.count('evaluation')>=2 and roles.count('source')>=1 and roles.count('owner')>=1,'missing independent role attestations')
    return {'signatures_verified':len(seen),'registry_sha256':registry_sha,'panel_sha256':expected['panel_sha256'],'cryptographic_verification_only':True,'external_identity_review_required':True,'training_admission':0,'final_evaluation_admission':0}
def init_private(root):
    root=pathlib.Path(root);root.mkdir(mode=0o700,parents=False,exist_ok=False)
    for name,value in [('panel.json',[]),('attestations.json',[]),('registry.json',{'scope':'flash-review-v1','keys':[]})]:
        fd=os.open(root/name,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,'w') as f:json.dump(value,f)
def authorize_real_training(*args,**kwargs):
    raise PermissionError('Foundation55: no owner-pinned live registry, authenticated independent approvals or approved real executor')
if __name__=='__main__':authorize_real_training()
