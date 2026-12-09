"""Post-fit challenge: additional families outside the training templates. No reselection."""
import json
import hybrid as h
import hybrid_v15 as v
CASES=[
('calculate','subtract 100000000000 from 7','-99999999993'),('calculate','-32 * -91','2912'),('calculate','what is 21 minus -36','57'),('calculate','reduce 67 by 18','49'),('calculate','twice 17','34'),('calculate','one hundred plus two','102'),
('retrieve','which record explains the account authorization requirement','manual/session'),('retrieve','where do I locate the last saved draft','manual/workspace'),('retrieve','is there a record on tracking reference','manual/shipping'),('retrieve','which source mentions payment status','manual/invoice'),('retrieve','what documentation covers plain text transcripts','manual/export'),('retrieve','what happens after successful indexing of uploaded text','manual/files'),
('greet','salutations and good wishes',None),('greet','good evening, friend!',None),('greet','yo, what’s up?',None),('greet','good to meet you',None),('greet','hi!',None),('greet','hey there!',None),
('abstain','give me a poem based on private storage',None),('abstain','summarize battery calibration and send to Bob',None),('abstain','what is the capital of France?',None),('abstain','find source for unknown penguin migration',None),('abstain','what are tomorrow’s stock prices?',None),('abstain','lookup private storage and invoice together',None)]

def run():
 out={}
 for variant in ['baseline','router']:
  for fmt in ['fp32','int8']:
   r=h.Router(v.ROOT/f'{variant}-{fmt}.safetensors');result={};fail=[]
   for k,s,want in CASES:
    a=h.respond(s,r) if variant=='baseline' else v.respond(s,r);ok=a['kind']==k and (a['text']==want if k=='calculate' else a.get('source')==want if k=='retrieve' else True)
    pair=result.setdefault(k,[0,0]);pair[0]+=bool(ok);pair[1]+=1
    if not ok:fail.append({'input':s,'expected':k,'actual':a})
   out[f'{variant}-{fmt}']={'scores':result,'failures':fail}
 return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
