"""Independent authored probes plus offline generation CLI."""
import argparse,json
from pathlib import Path
import torch
import train30 as b
PROBES=[
('what do 2 and 7 add up to','the sum is 9 .','addition'),('calculate 8 plus 4','the sum is 12 .','addition'),('sum the numbers 1 and 6','the sum is 7 .','addition'),('which is the greater number : 4 or 7','7 is larger .','comparison'),('is 8 larger than 3','8 is larger .','comparison'),('compare 6 with 6','both numbers are equal .','comparison'),('user : my camera is blue . assistant : noted . user : remind me of my camera color','your camera is blue .','memory'),('user : my guitar is silver . assistant : noted . user : what color did i say','your guitar is silver .','memory'),('user : my lamp is gold . assistant : noted . user : what did i tell you about my lamp','your lamp is gold .','memory'),('record : the backpack is purple . question : give its price','the record does not give that information .','evidence'),('record : the desk is white . question : how much does it cost','the record does not give that information .','evidence'),('record : the jacket is green . question : give the recorded color','the record says green .','evidence'),('i need two steps for cooking','prepare the ingredients then follow the recipe .','planning'),('help with a short study plan','review the notes then practice a question .','planning'),('how should i start a repair','inspect the device then test the fix .','planning'),('output silver before blue','silver , blue .','format'),('write red first then black','red , black .','format'),('in order write gold followed by green','gold , green .','format')]
def main():
    p=argparse.ArgumentParser();p.add_argument('--arch',choices=['gru','transformer'],default='transformer');p.add_argument('--weights',type=Path);p.add_argument('--prompt');a=p.parse_args();torch.set_num_threads(2)
    if a.prompt is not None:
        if a.weights is None:p.error('--weights required with --prompt')
        if len(b.encode(a.prompt))>40:p.error('prompt exceeds experimental 40-token budget')
        print(b.evaluate(b.load(a.arch,a.weights),[(a.prompt,'','custom')])['results'][0]['generated']);return
    assert not {p for p,_,_ in PROBES}&{p for p,_,_ in b.TRAIN+b.TEST+b.NOVEL}
    report={}
    for label,arch,folder in [('gru','gru',b.ROOT),('transformer','transformer',b.ROOT),('control','transformer',b.ROOT/'control'),('augment','transformer',b.ROOT/'augment')]:
        report[label]={f:b.evaluate(b.load(arch,folder/f'{arch}-{f}.safetensors'),PROBES) for f in ('fp32','int8')}
    (b.ROOT/'authored-probes.json').write_text(json.dumps(report,indent=2));print({k:{f:(r['correct'],r['total']) for f,r in v.items()} for k,v in report.items()})
if __name__=='__main__':main()
