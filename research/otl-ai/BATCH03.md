# Batch 03 — continued CPU research
Original 120,768-parameter checkpoint resumed from 1000 to 1600 steps on CPU. Separate 451,968-parameter experimental model trained 400 steps from scratch with train-only lexical token vocabulary and answer-only cross entropy. See batch03-evaluation.json. Synthetic OOD probes scored 0/36. No production approval. The larger experiment saves optimizer/RNG but does not yet implement resume or evaluate INT8 accuracy.

Run from research/otl-ai with Python and existing PyTorch/safetensors/cryptography:
- Recover trusted v2 checkpoints, copy to resumed-v2; run python nano_v2.py --out resumed-v2 --steps 1600 --resume.
- python experiment_v3.py --out larger-v3 --steps 400
- python flash_v3.py prepare --out flash-v3-data
- python -W error::ResourceWarning -m unittest -v test_v3

For free local Flash acquisition, review the full immutable Qwen/Qwen3-0.6B-Base upstream revision and Apache-2.0 notices; install compatible huggingface_hub, transformers, peft and accelerate in an isolated local environment. python flash_v3.py acquire --out base --revision REVIEWED_FULL_SHA; python flash_v3.py train --base base --data flash-v3-data --out flash-adapter. Download and actual LoRA were not executed in the restricted environment. The generated examples are synthetic smoke data, not broad instruction tuning. No paid service. 

commerce_v3.py is an isolated SQLite reference implementation with Ed25519 signature verification, server-owned account plans, HMAC API-key digests, revocation, atomic reservation and duplicate dispatch prevention. The caller must supply a trusted verified registry and trusted actual token counts; production integration needs shared Postgres storage, key custody, immutable approval policy, authoritative Stripe entitlements, crash reconciliation and real provider limits. No production data, deployment or billing touched. Binary checkpoints supplied separately.
