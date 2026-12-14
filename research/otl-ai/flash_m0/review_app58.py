"""Local terminal review utility. No server, network, automatic approval or training.
Source text is shown only at explicit reviewer request; decisions are private.
"""
import argparse,base64,hashlib,json,os,pathlib,sqlite3,stat,sys,time,tempfile
from review55 import private_file,openssl,require,key_der
from review53 import canonical
from ledger54 import filehash,hexhash
from data_gate import validate_manifest
def digest(b):return hashlib.sha256(b).hexdigest()
class Review:
    def __init__(self,root,source,expected):
        self.root=pathlib.Path(root);self.source=pathlib.Path(source)
        require(self.root.is_dir() and not self.root.is_symlink() and self.root.stat().st_uid==os.getuid() and stat.S_IMODE(self.root.stat().st_mode)==0o700,'private root')
        p=private_file(self.root,'index.json');require(hexhash(expected) and filehash(p)==expected,'index commitment')
        self.index=json.loads(p.read_text());require(self.index['schema']=='flash-private-source-review-v1','schema')
        validate_manifest(self.source,self.index['source_manifest'])
        self.pin=expected;self.items={r['id']:r for r in self.index['items']}
        require(len(self.items)==len(self.index['items']),'duplicate item')
        self.db=self.root/'decisions.sqlite'
        if not self.db.exists():
            fd=os.open(self.db,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
        private_file(self.root,self.db.name)
        with sqlite3.connect(self.db) as db:
            db.execute('CREATE TABLE IF NOT EXISTS scope (pin TEXT PRIMARY KEY)')
            db.execute('INSERT OR IGNORE INTO scope VALUES (?)',(expected,))
            require(db.execute('SELECT pin FROM scope').fetchall()==[(expected,)],'database scope')
            db.execute('CREATE TABLE IF NOT EXISTS decisions (id TEXT PRIMARY KEY,item_hash TEXT,decision TEXT,reason TEXT)')
        self.lookup={}
    def show(self,id):
        require(id in self.items,'unknown item');r=self.items[id];split=r['split']
        if split not in self.lookup:
            import pyarrow.parquet as pq
            rows=pq.read_table(self.source/(split+'.parquet'),columns=['message_id','parent_id','message_tree_id','text','role']).to_pylist()
            self.lookup[split]={x['message_id']:x for x in rows}
        rows=self.lookup[split];a=rows[id];p=rows[a['parent_id']]
        require(a['message_tree_id']==p['message_tree_id']==r['tree'] and a['role']=='assistant' and p['role']=='prompter','source mapping')
        require(digest(p['text'].encode())==r['prompt_sha256'] and digest(a['text'].encode())==r['answer_sha256'],'text integrity')
        return {'id':id,'prompt':p['text'],'answer':a['text']}
    def decide(self,id,decision,reason):
        require(decision in ('accept','reject','uncertain') and isinstance(reason,str) and 0<len(reason.strip())<=1000,'decision/reason')
        self.show(id) # verify source text before recording
        with sqlite3.connect(self.db) as db:
            db.execute('INSERT OR REPLACE INTO decisions VALUES (?,?,?,?)',(id,digest(canonical(self.items[id])),decision,reason.strip()))
    def status(self):
        with sqlite3.connect(self.db) as db:counts=dict(db.execute('SELECT decision,count(*) FROM decisions GROUP BY decision'))
        return {'items':len(self.items),'decisions':counts,'pending':len(self.items)-sum(counts.values()),'training_admission':0}
    def next_id(self):
        with sqlite3.connect(self.db) as db:done={x[0] for x in db.execute('SELECT id FROM decisions')}
        return next((i for i in self.items if i not in done),None)
    def export(self,signer,key_name,output):
        require(isinstance(signer,str) and bool(signer.strip()),'signer required')
        key=private_file(self.root,key_name);require(pathlib.Path(output).name==output,'local filename only')
        with sqlite3.connect(self.db) as db:
            rows=[dict(id=i,item_sha256=h,decision=d,reason=r) for i,h,d,r in db.execute('SELECT * FROM decisions ORDER BY id')]
        require(all(r['id'] in self.items and r['item_sha256']==digest(canonical(self.items[r['id']])) for r in rows),'altered decisions')
        payload=dict(scope='flash-source-review-decisions-v1',index_sha256=self.pin,signer=signer,issued=int(time.time()),decisions=rows,training_admission=0)
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'message';p.write_bytes(canonical(payload))
            sig=openssl(['pkeyutl','-sign','-inkey',str(key),'-rawin','-in',str(p)])
        require(len(sig)==64,'Ed25519 signature required')
        fd=os.open(self.root/output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f:f.write(canonical(dict(payload=payload,signature_b64=base64.b64encode(sig).decode())))
        return {'exported_decisions':len(rows),'signed_packet_sha256':filehash(self.root/output),'identity_verified':False,'training_admission':0}
def main():
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('source');p.add_argument('index_sha256')
    args=p.parse_args();require(sys.stdin.isatty() and sys.stdout.isatty(),'private interactive terminal required')
    r=Review(args.root,args.source,args.index_sha256)
    while True:
        print(json.dumps(r.status()));i=r.next_id()
        cmd=input('next / show ID / export / quit: ').strip()
        if cmd=='quit':return
        if cmd=='export':
            print(r.export(input('Signer identity: '),input('Private key filename: '),input('New local output filename: ')));continue
        if cmd=='next' and i is None:continue
        if cmd.startswith('show '):i=cmd[5:]
        elif cmd!='next':continue
        # JSON escaping prevents terminal-control sequences from source text.
        print(json.dumps(r.show(i),ensure_ascii=True))
        d=input('accept / reject / uncertain / skip: ').strip()
        if d!='skip':r.decide(i,d,input('Reason (do not copy private text): '))
if __name__=='__main__':main()
