"""Count exact post-audit candidate tokens; persist reproducible licensed source shards.
Never admits a historical continuation corpus. A source document is stored only once.
"""
import argparse,ast,collections,functools,gzip,hashlib,itertools,json,pathlib,random,re,tarfile,unicodedata
PAD,BOS,SEP,EOS=256,257,258,259
ROOT=pathlib.Path(__file__).resolve().parent.parent
def tokenizer():
    p=ROOT/'foundation01/foundation01-code.tar.xz'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='3bc0b9f4a9f9e2f7175fa927e37eb5d39c379ce5140e9f76c51f08b3fe46f849'
    with tarfile.open(p,'r:xz') as z:s=z.extractfile('legacy_model.py').read().decode()
    cls=next(n for n in ast.parse(s).body if isinstance(n,ast.ClassDef) and n.name=='BPE')
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'verified-legacy-bpe','exec'),globals())
    specs=[('foundation11/tokenizer.json','bf90529943250e2ea38df585d3645af1095aa3931148d8c18a52f5a3416ce0de'),('foundation12/tokenizer-extension.json','566cdc01b439009cbb2645050d1317f4977ebde359b3657299a100128458f102')]
    result=[]
    for name,sha in specs:
        raw=(ROOT/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==sha;result.append(BPE(json.loads(raw)))
    assert [x.size for x in result]==[772,1028]
    return result
def counter(tok):
    @functools.lru_cache(maxsize=262144)
    def piece(p):return len(tok.encode(p))
    return lambda s:2+sum(piece(p) for p in tok.pieces(s))
def run(corpus,out):
    q=json.loads((corpus/'qualification.json').read_text())
    assert q['continuation_admitted_tokens']==0 and q['cutoff']==200000
    source=corpus/'train-qualified.jsonl'
    with source.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==q['corpus']['train']['sha256']
    t0,t1=tokenizer();c0,c1=counter(t0),counter(t1)
    out.mkdir(parents=True,exist_ok=False)
    totals=[0,0];n=0;last=-1;milestones={};shards=[];shard=None;shard_file=None;shard_totals=[0,0];shard_n=0
    def finish():
        nonlocal shard,shard_file,shard_n,shard_totals
        if shard is None:return
        shard.close();shard_file.close()
        path=out/f'candidate-{len(shards):03d}.jsonl.gz'
        with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        shards.append({'file':path.name,'bytes':path.stat().st_size,'sha256':digest,'documents':shard_n,'tokens_772':shard_totals[0],'tokens_1028':shard_totals[1]})
        shard=None;shard_file=None;shard_n=0;shard_totals=[0,0]
    with source.open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line);i=r['id'];s=r['text']
            assert i>last and i!=569570;last=i
            a,b=c0(s),c1(s)
            if n<64:
                assert a==len(t0.encode(s))+2 and b==len(t1.encode(s))+2
                assert t0.decode(t0.encode(s))==s and t1.decode(t1.encode(s))==s
            if shard is None:
                shard_file=(out/f'candidate-{len(shards):03d}.jsonl.gz').open('xb')
                shard=gzip.GzipFile(filename='',mode='wb',fileobj=shard_file,mtime=0,compresslevel=6)
            shard.write((json.dumps({'upstream_id':i,'text':s,'text_sha256':hashlib.sha256(s.encode()).hexdigest(),'tokens_772':a,'tokens_1028':b},ensure_ascii=False,separators=(',',':'))+'\n').encode())
            n+=1;shard_n+=1;totals[0]+=a;totals[1]+=b;shard_totals[0]+=a;shard_totals[1]+=b
            for j,vocab in enumerate((772,1028)):
                for target in (20_000_000,100_000_000):
                    key=f'{vocab}:{target}'
                    if totals[j]>=target and key not in milestones:milestones[key]={'tokens':totals[j],'documents':n,'last_upstream_id':i}
            if shard_totals[0]>=10_000_000:finish()
    finish()
    assert n==q['corpus']['train']['documents']
    assert sum(s['documents'] for s in shards)==n
    assert [sum(s[f'tokens_{v}'] for s in shards) for v in (772,1028)]==totals
    result={'source':'roneneldan/TinyStories','source_revision':q['revision'],'license':'CDLA-Sharing-1.0','source_license_url':'https://cdla.dev/sharing-1-0/','scope':'independent audited candidate corpus only; historical continuation blocked','excluded_raw_index':569570,'documents':n,'tokens_772':totals[0],'tokens_1028':totals[1],'milestones':milestones,'shards':shards,'qualification':q,'historical_continuation_admitted_tokens':0}
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'ATTRIBUTION.txt').write_text('Source: roneneldan/TinyStories, TinyStoriesV2-GPT4-train.txt\nPinned revision: '+q['revision']+'\nLicense: CDLA-Sharing-1.0 (https://cdla.dev/sharing-1-0/)\nSource URL: https://huggingface.co/datasets/roneneldan/TinyStories\nModified: filtered exact/near duplicates and held-out passage overlap, normalized formatting, added provenance and counts.\nNot an admitted historical continuation corpus.\n')
    print('PREFIX_MILESTONES',json.dumps({k:v for k,v in result.items() if k not in ('qualification','shards')}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('corpus',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args();run(a.corpus,a.out)
