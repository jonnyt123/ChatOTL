"""Collect edition/contributor evidence from pinned GITenberg revisions.
Evidence only: no automatic rights clearance or historical corpus admission.
"""
import concurrent.futures,hashlib,json,pathlib,re,urllib.request
import yaml
ROOT=pathlib.Path(__file__).resolve().parent.parent
def blob(raw):return hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
def evidence(r):
    raw=pathlib.Path(r['stored_path']).read_bytes()
    assert blob(raw)==r['stored_blob'],r['id']
    url=f"https://raw.githubusercontent.com/{r['repo']}/{r['revision']}/metadata.yaml"
    with urllib.request.urlopen(url,timeout=25) as f:meta=f.read(262144)
    d=yaml.load(meta,Loader=yaml.BaseLoader)
    assert str(d['identifiers']['gutenberg'])==str(r['id'])
    people=[]
    def walk(x,role=''):
        if isinstance(x,dict):
            if 'agent_name' in x:people.append({'role':role,'name':x['agent_name'],'death':x.get('deathdate'),'agent_id':x.get('gutenberg_agent_id')})
            else:
                for k,v in x.items():walk(v,k)
        elif isinstance(x,list):
            for v in x:walk(v,role)
    walk(d.get('creator',{}));walk(d.get('contributor',{}))
    lines=raw.decode('utf-8-sig').splitlines()
    marks=[]
    for i,line in enumerate(lines[:350],1):
        if re.search(r'(?i)copyright|published|edition|translated by|edited by|illustrated by|introduction by|^ *18\d\d *$|^ *19\d\d *$',line) and len(line)<350:
            marks.append({'line':i,'text':line.strip()})
    flags=[]
    if not people:flags.append('no contributor identity')
    for p in people:
        death=p['death']
        if not death or not str(death).isdigit() or int(death)>1971:flags.append('contributor term requires review: '+p['name'])
    if len(people)>1:flags.append('multiple contributors')
    if str(d.get('rights','')).lower()!='public domain in the usa.':flags.append('US rights statement requires review')
    if not any(re.search(r'\b(?:18\d\d|19[0-2]\d|1930)\b',m['text']) for m in marks):flags.append('historical edition date not evident in initial lines')
    return {'id':r['id'],'source_blob':r['stored_blob'],'metadata_url':url,'metadata_sha256':hashlib.sha256(meta).hexdigest(),'metadata_blob':blob(meta),'edition_identifier':d.get('edition_identifiers'),'original_year_claim':r.get('year'),'metadata_rights':d.get('rights'),'people':people,'title_page_evidence':marks,'flags':flags,'status':'quarantine: exact edition and contributor clearance not completed'}
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('output',type=pathlib.Path);a=p.parse_args()
    records=[]
    for phase in range(4,9):
        records+=json.loads((ROOT/f'foundation{phase:02d}/acquisition-manifest.json').read_text())['records']
    assert len(records)==44 and len({r['id'] for r in records})==44
    def safe(r):
        try:return evidence(r)
        except Exception as e:return {'id':r['id'],'error':repr(e),'status':'quarantine'}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:out=list(pool.map(safe,records))
    report={'jurisdictions':{'US':'https://www.copyright.gov/what-is-copyright/','Canada':'https://ised-isde.canada.ca/site/canadian-intellectual-property-office/en/guide-copyright'},'as_of':'2026-12-11','records':out,'metadata_retrieved':sum('metadata_sha256' in r for r in out),'admitted_training_tokens':0}
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('RIGHTS_EVIDENCE',json.dumps({'metadata_retrieved':report['metadata_retrieved'],'errors':[r for r in out if 'error' in r],'flags':[{'id':r['id'],'flags':r.get('flags',[]),'people':r.get('people',[])} for r in out if r.get('flags')]},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
