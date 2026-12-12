"""Conservative edition-specific original-body extraction from pinned sources.
A contiguous subset of a previously audited word sequence inherits its exact
32-word passage gate, but NOT historical-corpus clearance or legal advice.
"""
import argparse,hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation04'));from audit import book_body,git_blob_sha
sys.path.insert(0,str(ROOT/'foundation12'));from prepare import words
sys.path.insert(0,str(ROOT/'foundation13'));from count_and_shard import tokenizer,counter
SPECS=[
 {'id':271,'title':'Black Beauty','author':'Anna Sewell','author_death':1878,'original_publication':1877,'stated_print_edition':1911,'path':'foundation05/quarantine/pg271.txt','blob':'49707fa36c9c9811da3912dffd24db359e554ee7','first_line':136,'last_line':6027,'first_anchor':'01 My Early Home','last_anchor':'apple-trees.','old_body_sha':'fffe3968f58cbe9c40ff2af6e78ae1e4da9738921243eb2af338cecf74f97f00','excluded_additions':'front matter, modern transcriber credit and note, contents, all footer/license material','catalogue':'https://www.gutenberg.org/ebooks/271','catalogue_status':'Public domain in the USA; catalogue checked 2026-12-11'},
 {'id':244,'title':'A Study in Scarlet','author':'Arthur Conan Doyle','author_death':1930,'original_publication':1887,'stated_print_edition':1887,'path':'foundation07/quarantine/pg244.txt','blob':'1af02c22ca31561cd9bd147d63c05a468b0145b7','first_line':78,'last_line':4712,'first_anchor':'CHAPTER I. MR. SHERLOCK HOLMES.','last_anchor':'Ipse domi simul ac nummos contemplor in arca.', 'old_body_sha':'a50fcfbe2b6bab35765d12726f838863ef03e70c0f14a45d00446ee1b020fa96','excluded_additions':'all front matter including original transcriber and editor notes; all textual endnotes and footer/license; in-body numeric reference markers retained to avoid creating new word adjacencies','catalogue':'https://www.gutenberg.org/ebooks/244','catalogue_status':'Public domain in the USA; catalogue checked 2026-12-11'}]
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=pathlib.Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    t0,t1=tokenizer();c0,c1=counter(t0),counter(t1);records=[]
    for spec in SPECS:
        raw=(ROOT/spec['path']).read_bytes();assert git_blob_sha(raw)==spec['blob']
        old=book_body(raw);assert sha(old.encode())==spec['old_body_sha']
        lines=raw.decode('utf-8-sig').splitlines()
        subset='\n'.join(lines[spec['first_line']-1:spec['last_line']]).strip()
        assert subset.startswith(spec['first_anchor']) and spec['last_anchor'] in subset.splitlines()[-1]
        assert subset in old and 'project gutenberg' not in subset.lower() and 'transcriber’s note' not in subset.lower() and "transcriber's note" not in subset.lower()
        w=words(subset);v=words(old)
        pos=next(i for i in range(len(v)) if v[i:i+16]==w[:16]);assert v[pos:pos+len(w)]==w
        fn=f"pg{spec['id']}-original-body.txt";(a.out/fn).write_text(subset+'\n',encoding='utf-8')
        # Counts cover this single full text with BOS/EOS; not a claim of chapter split counts.
        n0,n1=c0(subset),c1(subset)
        assert n0==len(t0.encode(subset))+2 and n1==len(t1.encode(subset))+2
        row={**spec,'source_sha256':sha(raw),'candidate_file':fn,'candidate_file_sha256':sha((a.out/fn).read_bytes()),'body_sha256':sha(subset.encode()),'words':len(w),'tokens_772':n0,'tokens_1028':n1,'contiguous_audited_word_subset':True,'full_audit_commit':'4c07e6696d2824e4cfff608d9597f77e925bad47','original_work_general_term_expired_canada':True,'original_work_public_domain_us_catalogue':True,'review_status':'original-body candidate; modern extra matter excluded; historical source comparison unavailable; no training admission'}
        records.append(row);print('EDITION_BODY',json.dumps(row),flush=True)
    report={'records':records,'total_words':sum(r['words'] for r in records),'tokens_772':sum(r['tokens_772'] for r in records),'tokens_1028':sum(r['tokens_1028'] for r in records),'policy_sources':['https://www.gutenberg.org/policy/license','https://www.gutenberg.org/help/no_sweat_copyright.html','https://ised-isde.canada.ca/site/canadian-intellectual-property-office/en/guide-copyright'],'status':'quarantine; exact source edition-body scope established, no final legal clearance or historical corpus comparison','admitted_training_tokens':0}
    (a.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{sha(f.read_bytes())}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('EDITION_BODY_RESULT',json.dumps({k:v for k,v in report.items() if k!='records'}),flush=True)
if __name__=='__main__':main()
