# Foundation59 — matched compositional learning

Scope: synthetic-only Flash research. The real conversational pilot remains disabled.
Nano's archived snapshot and production are untouched.

## Reproduction

Use the pinned CPU environment in the Foundation59 workflows. From flash_m0:

    python -m unittest -v test59.py test58.py test57.py test56.py test55.py test54.py test_model.py
    python run59.py /verified/f58/synthetic-step400.pt /new/f59-output /new/f59-ledger.sqlite
    python verify59.py /verified/f58/synthetic-step400.pt /verified/f59-output /new/audit.json

The parent checkpoint must match the F58 published SHA256. The synthetic train
set uses only 3- and 4-symbol sequences, so all F58 two-symbol prompts are
excluded. All valid operands with the same sorted multiset are confined to one
panel. The train alphabet is A-H; the new-symbol panel uses I-P. The new-wording
panel uses an unseen deterministic template; it is not independently authored
human language. The longer panel uses 5- and 6-symbol sequences. Operations
include two-operation programs, but their operation families are shared across
splits. Invalid operation names are distinct between training and abstention
evaluation; their combination with unseen symbols is a confounded test, not
an isolated measurement of operator recognition.

Two trained arms consume the same exact 1200 logical batch-eight updates and
24 recovery replay updates. The continuation retains step400 weights and
optimizer moments; the fresh arm starts independently. Frozen control has zero
updates. All outcomes are measured after the fixed update cap, not used to
choose a stopping point. F58 remains a regression control: the continuation and
fresh arms both regress on its archived holdout. Neither is promoted.

The synthetic ledger is isolated from the real pilot. It precharges fixed
reservations before each of four child processes, retains outstanding work on
failure, reopens SQLite between workloads and records wait4 CPU. It has a 2448
total-update ceiling including replay, 5013504 padded position ceiling and 2400
CPU-second ceiling. Each child is capped at 600 CPU seconds. This is local
trusted fixed-script enforcement, not a general process sandbox or a
cross-run distributed ledger. The immutable result includes the completed
reservation report. The original real pilot remains context256 with at most
four arms, 6000 primary updates each, 24000 total primary updates, 49152000
positions and 43200 CPU seconds, with no real training authorized.

Trained inference evaluates 32 fixed new-combination cases per trained arm,
using training-only calibration for selective fixed INT8. Cached and full-prefix
outputs must match, including greedy EOS behavior; numerical threshold 1e-5.
Short-sequence timings are not comparable to F57 near-context-limit throughput.
No quantized variant is promoted.

## Review verification

review59.verify_export(root,index_pin,registry_pin,packet_name) verifies the
F58 application's private signed decision export against independently supplied
index and registry SHA256 commitments. The owner-controlled private registry
must have schema flash-source-registry-v1, index_sha256, issued, expires, and
keys (id, public_key filename, fingerprint, revoked). Registry lifetime is
limited to 30 days. Key fingerprints are SHA256 of Ed25519 public DER.
Registry enrollment and the pin must be authenticated out of band; local
signature verification is not evidence of human identity or actual review.
The function reports accepted/rejected/uncertain counts and pending records
without revealing source text. No real identities, keys, approvals or private
corpus data are committed. Tests use fictional records and temporary keys.

## Disposition

Retain F58 and both F59 synthetic research controls. The failure on all unseen
symbols and high false-abstention rate on unfamiliar valid instructions rule
out broader competence claims. Future research should isolate novel operator
names from novel symbols, use a symbol-neutral representation or explicit
copy inductive bias, and compare archive retention against a training-only
replay strategy without exposing archived holdouts.
