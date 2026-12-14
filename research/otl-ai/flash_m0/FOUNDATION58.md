# Foundation58: compositional learning and quantization research

All neural work uses original synthetic fixtures only, outside the disabled real-data pilot.
No Nano updates, external pretrained weights, conversational training, or architecture promotion.

## Reproduce

Use the CPU environment pinned by .github/workflows/flash58.yml. From this directory:

    python -m unittest -v test58.py test57.py test56.py test55.py test54.py test_model.py
    python learn58.py /tmp/flash58-learning
    python probe58.py /tmp/flash58-quant
    python verify58.py /path/to/retained/learning-output /tmp/flash58-audit.json

The composition panel contains 64 ordered operand pairs across four operations.
The deterministic partition assigns 32 pairs to train, 16 to validation and 16 to holdout.
All four operations for each ordered pair stay in its split. The fixed step400 checkpoint
is evaluated without selection or tuning on holdout scores. The 20-step replay is recovery
only. This is a narrow diagnostic; the operands, syntax and operations are shared across
splits, and reversed ordered pairs can occur in different splits. It does not demonstrate
general language or reasoning competence. The retained checkpoint contains synthetic-only
weights and optimizer/sampler state. Load only the pinned research artifacts with verified
SHA256, using weights_only=True for the PyTorch checkpoint.

The quantization probe measures fixed per-layer activation scales from synthetic calibration,
per-output-channel symmetric int8 weights and actual integer matmul with int32 accumulation.
Shape-independent scaling removes the measured dynamic-scale cache mismatch in this panel.
All fixed-scale alternatives are slower than FP32 cached on the tested runner and none passes
all cross-precision gates. The dynamic and fixed modes remain research-only. Timing is shared
process, not isolated per-mode RSS. No quantized weights retained.

## Private source review utility

Reconstruct the Foundation57 private index locally using acquire57.py and its pinned inputs.
Keep the source directory and index in owner-controlled storage; do not upload them.
Run from a private terminal:

    python review_app58.py /private/review /private/source <trusted-index-sha256>

The expected hash must be supplied independently from the trusted reconstruction, not inferred
from an arbitrary index. The tool validates all source-file hashes and each displayed item's
prompt/answer hashes and tree/parent relationship. It records explicit accept/reject/uncertain
decisions in a private SQLite database. Export requires a locally supplied private signing key
and writes a new private signed packet; it does not enroll or authenticate the reviewer.
Use one independent reviewer per private working directory. No actual review approvals are
created by CI. The unit tests use only fictional records and ephemeral keys. Do not include
raw personal data in reasons. The terminal utility is not a multi-user service; the separate
source approval, authenticated identity and final evaluation gates remain mandatory.

## Resource boundaries

Learning and quantization jobs have hard per-process CPU caps of 600 seconds and workflow
wall timeouts; the frozen binary audit has a 120-second CPU cap. Their reported process CPU
intervals are not a complete runner or distributed process-tree accounting measurement.
The previous Ledger54/57 code and real-data budget remain unchanged; no real pilot ledger
is created or reset. Persistent aggregate enforcement across distributed real training jobs
remains outstanding. Actual real training is still fail-closed, with the original context256,
four arms, 6000 updates per arm, 24000 primary updates, 49152000 positions and 43200 CPU seconds.
