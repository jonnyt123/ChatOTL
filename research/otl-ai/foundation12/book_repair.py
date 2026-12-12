"""Pinned main-text extraction for two overlapping public-domain editions.
No changes to raw files; no automatic corpus admission.
"""
import hashlib,json,pathlib,re,sys,unicodedata
ROOT=pathlib.Path(__file__).resolve().parent.parent
SPECS={
 16487:('cf7a858c7304cebe1ceba1348aa90e12b4bb8334',253,5043,'THE STORY OF THE LIVING MACHINE.','INDEX.',5457,'==THE LIBRARY OF USEFUL STORIES.==','H. W. Conn',1917,1903),
 20522:('1c2470577513be03b08a5ef3c1efbc0fdc6b3e7f',215,6809,'THE STORY OF THE MIND','INDEX',7310,'LIBRARY OF USEFUL STORIES','James Mark Baldwin',1934,1905),
}
WORDS=re.compile(r"[^\W_]+(?:'[^\W_]+)*")
def words(s):
    return WORDS.findall(unicodedata.normalize('NFKC',s).lower().replace('’',"'"))
def git_sha(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
def extract(i,raw):
    expected,start,end,first,last,ad,ad_marker,author,death,edition=SPECS[i]
    if git_sha(raw)!=expected:raise ValueError('pinned source mismatch')
    lines=raw.decode('utf-8-sig').splitlines(keepends=True)
    if (lines[start-1].strip(),lines[end-1].strip(),lines[ad-1].strip())!=(first,last,ad_marker):
        raise ValueError('edition boundary mismatch')
    assert start<end<ad
    body=''.join(lines[start-1:end-1]).strip()
    return body,{'id':i,'author':author,'author_death':death,'edition_year':edition,'source_git_blob':expected,
    'source_sha256':hashlib.sha256(raw).hexdigest(),'start_line_inclusive':start,'end_line_exclusive':end,
    'advertisement_start_line':ad,'body_sha256':hashlib.sha256(body.encode()).hexdigest(),
    'normalized_words':len(words(body)),'rights_scope':'historical author main text candidate; modern editorial, illustrations and third-party material not cleared',
    'rights_evidence':[f'https://www.gutenberg.org/ebooks/{i}','https://cda-cb.gc.ca/en/unlocatable-owners/general-information-0'],
    'status':'quarantine','training_tokens':None}
def main():
    records=[];bodies=[]
    for i in SPECS:
        raw=(ROOT/'foundation05/quarantine'/f'pg{i}.txt').read_bytes()
        body,report=extract(i,raw);records.append(report);bodies.append(words(body))
    a,b=bodies
    left={tuple(a[i:i+32]) for i in range(len(a)-31)}
    right={tuple(b[i:i+32]) for i in range(len(b)-31)}
    overlap=len(left&right)
    assert overlap==0,overlap
    print('BOOK_REPAIR',json.dumps({'records':records,'shared_32word_windows_after_trim':overlap,'admitted_training_tokens':0}))
if __name__=='__main__':main()
