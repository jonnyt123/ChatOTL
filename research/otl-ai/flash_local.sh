#!/bin/sh
# Explicit local execution only; no cloud jobs or paid endpoints.
set -eu
cd "$(dirname "$0")"
case "${1:-}" in
  check) python -c 'import torch, transformers, peft, accelerate, huggingface_hub; print("MPS available:",torch.backends.mps.is_available(),"CUDA available:",torch.cuda.is_available())' ;;
  acquire) test "$#" -eq 3; python flash_v3.py acquire --out "$2" --revision "$3" ;;
  prepare) test "$#" -eq 2; python flash_v3.py prepare --out "$2" ;;
  train) test "$#" -eq 5; HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DISABLED=true python flash_v3.py train --base "$2" --data "$3" --out "$4" --steps "$5" ;;
  *) echo 'Usage: sh flash_local.sh check | acquire DIR SHA | prepare DIR | train BASE DATA OUT STEPS' >&2; exit 2;;
esac
