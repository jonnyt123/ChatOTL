# OTL Nano — ChatOTL model laboratory

All Foundation experiments are part of the OTL Nano research program. See the [v1.0 completion charter](NANO_V1_COMPLETION.md) for scope, stopping rules and required evidence. Legacy identifiers and paths are preserved. OTL Flash, OTL Core and OTL Reason are planned family names, not current releases.
Experimental research only; no production deployment, paid jobs or automatic publishing. The initial model is a randomly initialized 72,000-parameter byte-level causal transformer. Original synthetic arithmetic examples are not customer data.

From this directory, in an existing free CPU environment with the dependencies installed:
```
python otl.py --steps 160 --seed 42
python -m unittest -v test_otl
```
Produces float32 and int8 storage safetensors and a checksum manifest. Int8 weights are dequantized for inference; no accelerated int8 kernel is claimed. Initial local CPU run: held-out cross-entropy 31.0311 to 1.11635, int8 1.12379; arithmetic exact match 0/4. Not production ready. These checks are engineering smoke tests, not general intelligence benchmarks.

Optional offline LoRA: install compatible transformers/peft/accelerate in an isolated environment, obtain a license-reviewed local foundation checkpoint, and run finetune.py with --base, --base-license, --dataset and --out. Each JSONL row requires text, source, license, authorized=true. These declarations require human provenance review; they are not license verification. No customer logs. This path has not been executed.

Integration: existing lib/ai/providers.ts already speaks OpenAI-compatible /v1/chat/completions, while app/api/chat/route.ts authenticates and consumes message quota. Future production models must use a separately authenticated, approved endpoint and explicit model allowlist and plan entitlement; never replace DeepSeek globally or bypass quota. Do not set AI_BASE_URL or AI_MODEL for production research weights. Validate streaming, cost ceilings, security, licensing, quality and rollback before enabling. No changes to application, billing, database, deployment or automations in this branch.
