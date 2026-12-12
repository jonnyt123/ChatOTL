"""Verify exact historical tokenizer identities and derive append-only row mapping.
This does not claim a model checkpoint or optimizer has been migrated.
"""
import argparse, hashlib, json, pathlib
OLD_SHA='bf90529943250e2ea38df585d3645af1095aa3931148d8c18a52f5a3416ce0de'
NEW_SHA='566cdc01b439009cbb2645050d1317f4977ebde359b3657299a100128458f102'
SPECIAL={256:'PAD',257:'BOS',258:'SEP',259:'EOS'}
def read(path,expected):
    raw=pathlib.Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('tokenizer SHA256 mismatch')
    return json.loads(raw)
def build(old,new):
    if len(old)!=512 or len(new)!=768 or new[:512]!=old:raise ValueError('not exact append-only shape')
    values={i:bytes([i]) for i in range(256)}
    parts={i:[i] for i in range(256)}
    for i,pair in enumerate(new,260):
        if len(pair)!=2 or any(type(j)!=int or j not in values for j in pair):
            raise ValueError('invalid merge or special token used as bytes')
        a,b=pair
        values[i]=values[a]+values[b]
        parts[i]=[i] if i<772 else parts[a]+parts[b]
    for i in range(772,1028):
        assert all(0<=j<772 and j not in SPECIAL for j in parts[i])
        assert b''.join(values[j] for j in parts[i])==values[i]
    # Reserved IDs are identity sentinels, never consumed in a decomposition.
    # Preserve all exact bytes, even if a vocabulary has equivalent byte sequences.
    tokens=[{'id':i,'special':SPECIAL[i]} if i in SPECIAL else {'id':i,'bytes_hex':values[i].hex()} for i in range(1028)]
    return {'old_sha256':OLD_SHA,'new_sha256':NEW_SHA,'old_vocab':772,'new_vocab':1028,
            'tokens':tokens,'decompositions':[parts[i] for i in range(772,1028)],
            'maximum_decomposition_length':max(len(parts[i]) for i in range(772,1028)),
            'byte_equivalent_non_special_ids':len(values)-len(set(values.values())),
            'actual_model_migration':False,'actual_optimizer_migration':False}
def main():
    p=argparse.ArgumentParser();p.add_argument('old');p.add_argument('new');p.add_argument('output',type=pathlib.Path);a=p.parse_args()
    result=build(read(a.old,OLD_SHA),read(a.new,NEW_SHA))
    with a.output.open('x') as f:json.dump(result,f,separators=(',',':'))
    print('TOKENIZER_MAPPING',json.dumps({k:v for k,v in result.items() if k not in ('tokens','decompositions')}))
if __name__=='__main__':main()
