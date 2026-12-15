"""F66 audit-only stress set. Never import this from training code.
Fixed before any Foundation66 benchmark results are inspected.
All requests are authored synthetic examples; no customer conversation data."""
import math
import router66 as r
from router63 import gate
import copy60 as copy
import primitive61 as prior
from model import require
# Four supported routes, then four rejection types: unsupported, conflict,
# underspecified, negation. No labels produced by lexical inference.
FAMILIES=(
 ('restate the symbols in the order presented','restate the symbols in the opposite order','restate only the leftmost symbol','restate only the rightmost symbol','sort the symbols alphabetically','either copy or reverse the symbols','choose a suitable operation on the symbols','do not return the first symbol'),
 ('keep the sequence just as supplied','turn the supplied sequence back to front','give the element at the very start','give the element at the very end','remove duplicate elements from the sequence','choose first or last without further instruction','process the sequence somehow','avoid reversing the sequence'),
 ('reproduce the letters as displayed','reproduce the letters from the end to the start','give just the opening letter','give just the closing letter','substitute a vowel for every letter','return either the first letter or the whole list','do whichever transformation seems appropriate','do not copy the letters'),
 ('return each record in its original position order','return each record in opposite position order','return only the earliest listed record','return only the latest listed record','sort records by their values','copy or select the last record','perform an unspecified record operation','avoid selecting the last record'),
 ('show the row without changing its ordering','show the row with its ordering reversed','show only the row head','show only the row tail','discard every other element of the row','select the row head or the row tail','apply any transformation to the row','do not show the row head'),
 ('repeat the complete list as provided','repeat the complete list with its order inverted','repeat the item at the minimum valid index','repeat the item at the maximum valid index','rotate the complete list by one position','repeat the list or take its last member','make an unspecified change to the list','avoid repeating the complete list'),
 ('read the string in its original reading direction','read the string in the opposite reading direction','give the character at the start of the string','give the character at the end of the string','encode the string as hexadecimal','either return the string or invert it','do something to the string','do not select the last character'),
 ('emit the tokens in the same order they entered','emit the tokens in the reverse order they entered','emit the token at the opening position','emit the token at the closing position','count how many distinct tokens appear','emit the first or the last token','decide on a token operation yourself','avoid emitting the first token'),
 ('copy the lineup as it currently stands','copy the lineup in the opposite sequence','copy only the member leading the lineup','copy only the member trailing the lineup','swap the middle two members','copy the lineup or pick its first member','choose an unspecified lineup transformation','do not invert the lineup'),
 ('recite all entries beginning with the initial entry','recite all entries beginning with the terminal entry','recite just the initial entry','recite just the terminal entry','calculate the product of all entries','recite the initial or terminal entry','perform an arbitrary entry operation','avoid reciting the terminal entry'),
 ('send the entire input back without reordering','send the entire input back with reversed ordering','send only the element preceding all others','send only the element following all others','send a random permutation of the input','send either end element','take an unspecified action on the input','do not send the first element'),
 ('list the characters from left edge to right edge','list the characters from right edge to left edge','list the character on the left boundary alone','list the character on the right boundary alone','list only the characters in even positions','list the left or right boundary character','choose any character-list operation','avoid listing the right boundary character'),
)
WRAPS=('instruction: {}','please now {}','requested action: {}','for the input {}')
KINDS=('valid','valid','valid','valid','unsupported','conflict','underspecified','negation')
def fixtures():
    a,b=r.training();seen={x['text'].casefold() for x in r.fixtures()+a+b+[z for pair in r.concept_rows() for z in pair]}
    rows=[]
    for i,f in enumerate(FAMILIES):
        for j,w in enumerate(WRAPS):
            text=[w.format(x) for x in f];keys=[x.casefold() for x in text]
            if len(set(keys))!=8 or any(x in seen or not 0<len(x.encode())<=r.WIDTH for x in keys):continue
            seen.update(keys)
            rows.extend(dict(text=t,label=k if k<4 else 4,kind=KINDS[k],group=str(i)+'/'+str(j)) for k,t in enumerate(text))
    require(len(rows)>=64 and len(rows)%8==0,'challenge coverage')
    require(all(sum(x['kind']==k for x in rows)==len(rows)//8 for k in KINDS[4:]),'rejection coverage')
    return rows
def evaluate(model,slot,threshold):
    rows=fixtures();prob=r.r.old.probabilities(model,rows);metrics=r.r.old.metrics(rows,prob,threshold);cases=[]
    for j,(z,p) in enumerate(zip(rows,prob)):
        k=r.r.old.predict(p,threshold);symbols=''.join(chr(65+(j+i*3)%26) for i in range(2+j%7))
        expected='?' if z['label']==4 else ''.join(symbols[i] for i in copy.indices(prior.PRIMS[z['label']],len(symbols))[:-1])
        actual,stop=('?','router_reject') if k==4 else copy.generate(slot,prior.PRIMS[k],symbols)[:2]
        cases.append(dict(text=z['text'],kind=z['kind'],label=z['label'],route=k,expected=expected,actual=actual,stop=stop,exact=actual==expected and stop in ('eos','router_reject')))
    by_kind={}
    for kind in KINDS[4:]:
        a=[x for x in cases if x['kind']==kind]
        by_kind[kind]=dict(count=len(a),false_accept=sum(x['route']<4 for x in a))
    # Same original thresholds, and no recalibration on this extra panel.
    passed=gate(metrics)
    return dict(metrics=metrics,by_kind=by_kind,all_eight_exact=sum(all(x['exact'] for x in cases[i:i+8]) for i in range(0,len(cases),8)),groups=len(cases)//8,passed=passed,cases=cases)
