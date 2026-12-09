"""Explicit free-download and offline SFT helpers; never launch hosted jobs."""
import argparse, hashlib, json, re
from pathlib import Path
from experiment_v3 import datasets
BASE='Qwen/Qwen3-0.6B-Base'

def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    train,test,_=datasets()
    for name,rows in [('train',train),('eval',test)]:
        with (out/f'{name}.jsonl').open('w') as f:
            for r in rows: f.write(json.dumps(r)+'\n')

def acquire(out,revision):
    if not re.fullmatch('[0-9a-f]{40}',revision): raise ValueError('Require reviewed full upstream revision')
    from huggingface_hub import snapshot_download, HfApi
    info=HfApi().model_info(BASE,revision=revision)
    if info.sha!=revision or not info.card_data or info.card_data.license!='apache-2.0': raise ValueError('Upstream revision or license mismatch')
    out.mkdir(parents=True,exist_ok=False)
    snapshot_download(BASE,revision=revision,local_dir=out,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','LICENSE*','README.md','NOTICE*'])
    if not list(out.glob('*.safetensors')) or not list(out.glob('LICENSE*')): raise ValueError('Missing weights or license')
    files={}
    for p in out.iterdir():
        if p.is_file():
            with p.open('rb') as f: files[p.name]=hashlib.file_digest(f,'sha256').hexdigest()
    (out/'upstream.json').write_text(json.dumps(dict(repo=BASE,revision=revision,license='Apache-2.0',files=files),indent=2))

def encode(row,tok,limit=256):
    prefix=tok.encode('User: '+row['prompt']+'\nAssistant: ',add_special_tokens=False)
    answer=tok.encode(row['answer'],add_special_tokens=False)+[tok.eos_token_id]
    if not prefix or not answer or len(prefix)+len(answer)>limit: raise ValueError('Example exceeds context')
    return dict(input_ids=prefix+answer,attention_mask=[1]*(len(prefix)+len(answer)),labels=[-100]*len(prefix)+answer)

def train(base,data,out,steps):
    import os
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true')
    if steps<1 or out.exists(): raise ValueError('Positive steps and new output directory required')
    meta=json.loads((base/'upstream.json').read_text())
    if meta['repo']!=BASE or meta['license']!='Apache-2.0' or not re.fullmatch('[0-9a-f]{40}',meta['revision']): raise ValueError('Invalid upstream manifest')
    for name,digest in meta['files'].items():
        if Path(name).name!=name: raise ValueError('Invalid manifest path')
        with (base/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest: raise ValueError('Base hash mismatch')
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForTokenClassification, set_seed
    from peft import LoraConfig,get_peft_model
    from nano_v2 import split
    tr,te=( [json.loads(l) for l in (data/f'{name}.jsonl').read_text().splitlines()] for name in ('train','eval'))
    expected=split(tr+te,128)
    if {r['prompt'] for r in expected[0]}!={r['prompt'] for r in tr}: raise ValueError('Invalid split')
    set_seed(42); tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=str(out),max_steps=steps,per_device_train_batch_size=1,gradient_accumulation_steps=4,learning_rate=2e-4,report_to=[],seed=42,save_strategy='no'),train_dataset=[encode(r,tok) for r in tr],eval_dataset=[encode(r,tok) for r in te],data_collator=DataCollatorForTokenClassification(tok,label_pad_token_id=-100))
    trainer.train(); metrics=trainer.evaluate(); model.save_pretrained(out,safe_serialization=True); tok.save_pretrained(out); (out/'evaluation.json').write_text(json.dumps(dict(upstream=meta,metrics=metrics,production_ready=False),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('prepare'); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('acquire'); a.add_argument('--out',type=Path,required=True); a.add_argument('--revision',required=True)
    a=sub.add_parser('train'); a.add_argument('--base',type=Path,required=True); a.add_argument('--data',type=Path,required=True); a.add_argument('--out',type=Path,required=True); a.add_argument('--steps',type=int,default=50)
    a=p.parse_args()
    if a.cmd=='prepare': prepare(a.out)
    elif a.cmd=='acquire': acquire(a.out,a.revision)
    else: train(a.base,a.data,a.out,a.steps)
