# OTL Flash M0 engineering milestone

This directory is the independent Flash lineage, initialized from scratch. The old Qwen-based Flash helper scripts are preserved but do not belong to this lineage. Nano's frozen checkpoint is neither a training input nor a base model.

## Reproduce

Use a clean CPU Python environment with torch==2.10.0 (CPU wheel), safetensors==0.7.0, packaging==25.0 and numpy==2.3.5. From this directory:

```sh
python -m py_compile model.py test_model.py smoke.py
python -m unittest -v test_model.py
python smoke.py /tmp/flash-m0-new-output
(cd /tmp/flash-m0-new-output && sha256sum -c SHA256SUMS)
```

Output must be a new directory. The only accepted optimizer input is the exact fixed 32 synthetic training fixtures. The 16 synthetic validation fixtures cannot be passed to train_steps. The eight-update-per-arm cap is enforced per training trajectory; replay repeats the same eight updates for interrupted-recovery comparison. There is no real-data training command. The smoke checkpoints and stored INT8 tensors are written to a temporary directory, actually verified/reloaded, hashed and discarded. The retained evidence contains no weights.

The two arms intentionally vary both architecture and tokenizer for integration coverage, not comparative model selection. Byte-pair merging is a single deterministic nonrecursive adjacent-byte pass; it is not a full BPE algorithm. Fit merges exclusively on training fixtures. The medium candidate may have fewer than 517 tokens because the tiny smoke corpus has fewer frequent pairs. The objective masks prompt/padding positions and supervises exactly one EOS per answer, with weight four in the smoke test. No forced EOS. The generation function returns EOS, budget, or context termination; malformed UTF-8 is represented with replacement characters. Neither teacher-forced EOS nor a synthetic code task establishes everyday assistant competence.

See CHARTER.json for proposed future data approval, finite budget and independent quality gates. These are not measured results or authorization to launch the full pilot. Production remains unchanged.
