"""Exact accounting with frozen M0 tokenizers; no fitting on unapproved data."""
import json,collections
from acquire52 import verify
def count(text,pairs):
    b=text.encode('utf-8');i=n=0
    while i<len(b):
        i+=2 if b[i:i+2] in pairs else 1;n+=1
    return n
def account(rows,root):
    p=root/'foundation51/flash-smoke-output';verify(p)
    manifest=json.loads((p/'tokenizers.json').read_text())
    pairs={bytes(x) for x in manifest['pairs']['pairs']}
    assert len(pairs)==86
    result={}
    for split in ('train','validation'):
        r=[x for x in rows if x['split']==split]
        counts=collections.Counter()
        for x in r:
            p,a=x['prompt'],x['answer']
            pb,ab=len(p.encode()),len(a.encode());pt,at=count(p,pairs),count(a,pairs)
            counts.update({'pairs':1,'prompt_utf8_bytes':pb,'answer_utf8_bytes':ab,
                'byte_input_positions':pb+ab+3,'byte_response_targets':ab+1,
                'pair_input_positions':pt+at+3,'pair_response_targets':at+1,
                'fits_byte_context256':int(pb+ab+3<=256),
                'fits_pair_context256':int(pt+at+3<=256),
                'fits_both_context256':int(max(pb+ab+3,pt+at+3)<=256)})
        result[split]=dict(counts)
    return {'scope':'fixed M0 tokenizers only; no training admission or fitting; no truncation','pair_vocab':347,'byte_vocab':261,'splits':result}
