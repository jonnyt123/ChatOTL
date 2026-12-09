# OTL Nano v2
Research only. CPU training, PyTorch 2.10.0, seed 42. From this directory:
```
python nano_v2.py --out checkpoints-v2 --steps 400
python nano_v2.py --out checkpoints-v2 --steps 1000 --resume
python -W error::ResourceWarning -m unittest -v test_v2
python prepare_flash.py --out flash-data
```
A run produced 127/230 exact matches at step 400 and 168/230 at step 1000, with INT8 167/230. These are synthetic in-distribution probes, not conversational or safety evaluations. Only original generated data was used. The downloadable checkpoints are not checked into Git. Only resume trusted local checkpoints; do not use arbitrary downloaded optimizer state.

Flash candidate: Qwen/Qwen3-0.6B-Base (Apache-2.0 as declared at https://huggingface.co/Qwen/Qwen3-0.6B-Base). Pin revision, retain notices and review terms before training. prepare_flash.py exports provenance-tagged train and eval JSONL separately. Existing finetune.py internally splits input; pass train.jsonl only to avoid contaminating external eval. The synthetic dataset is an engineering smoke corpus, not adequate general instruction training. No weights downloaded or LoRA executed because outbound DNS, dependencies and GPU were unavailable. No paid jobs.

release_policy.py is an offline reference implementation, not wired into production. Registry must be supplied by a trusted operator with an independently configured SHA-256, not a caller-provided hash. Approved status and reviews must come from a separate trusted evaluator. Both real entries fail closed. Production must derive plan, period, token budget and user ID server-side, use transactional shared durable storage and enforce token accounting across cancellation/retries, streaming, concurrent execution and crash recovery. Do not use SQLite in Vercel production. Settlement must use independently verified provider counts and reconciled reservations. No billing or inference calls performed.
