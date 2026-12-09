"""Offline LoRA on a locally downloaded, license-reviewed foundation model."""
import argparse, json, os
from pathlib import Path
from otl import validate
def main():
    p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,required=True); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--base-license',required=True,choices=['Apache-2.0','MIT']); p.add_argument('--steps',type=int,default=50); a=p.parse_args()
    if not a.base.is_dir() or a.steps<1: p.error('Local model directory and positive steps required')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true')
    rows=validate([json.loads(l) for l in a.dataset.read_text().splitlines() if l.strip()])
    if len(rows)<10: p.error('At least ten unique authorized examples required')
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling, set_seed
    from peft import LoraConfig, get_peft_model
    set_seed(42); t=AutoTokenizer.from_pretrained(str(a.base),local_files_only=True,trust_remote_code=False)
    if t.pad_token is None: t.pad_token=t.eos_token
    m=AutoModelForCausalLM.from_pretrained(str(a.base),local_files_only=True,trust_remote_code=False)
    m=get_peft_model(m,LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    data=[t(s,truncation=True,max_length=256) for s in rows]; cut=max(1,len(data)//5)
    trainer=Trainer(model=m,args=TrainingArguments(output_dir=str(a.out),max_steps=a.steps,per_device_train_batch_size=1,gradient_accumulation_steps=4,learning_rate=2e-4,report_to=[],seed=42,save_strategy='no'),train_dataset=data[cut:],eval_dataset=data[:cut],data_collator=DataCollatorForLanguageModeling(t,mlm=False))
    trainer.train(); metrics=trainer.evaluate(); m.save_pretrained(str(a.out),safe_serialization=True); t.save_pretrained(str(a.out)); (a.out/'evaluation.json').write_text(json.dumps({'base':str(a.base),'declared_base_license':a.base_license,'metrics':metrics,'production_ready':False},indent=2))
if __name__=='__main__': main()
