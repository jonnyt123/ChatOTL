# Foundation60 — structured symbol-independent copy specialist

This milestone is synthetic research only. No real conversational corpus or final evaluation
is admitted, and the archived Nano snapshot and original Flash real-training charter are unchanged.

## Reproduction

Use the pinned CPU environment in the Foundation60 workflows, from flash_m0:

    python -m unittest -v test60.py test59.py test58.py test57.py test56.py test55.py test54.py test_model.py
    python run60.py /verified/f58/synthetic-step400.pt /verified/f59/learning-output /new/f60-output /new/f60-ledger.sqlite
    python verify60.py /verified/f60-output /new/audit.json

The three fresh GRU specialist arms receive structured instructions and operand strings.
The neural encoder sees instruction tokens and operand length, not symbol identities.
The slot arm predicts positional class logits; pointer arms predict positions with learned
relative-position attention. Both learn EOS and rejection. A deterministic serializer copies
selected input characters. Composed execution recognizes explicit '+' separators in bare
program syntax and calls the learned primitive model; no hard-coded correct operation output.
This is a restricted interface, not an end-to-end language model or an NL parser. Archived
F58/F59 specialist panels reconstruct structured instructions from original fixture metadata,
so scores are not equivalent-input comparisons to historical raw-prompt causal model scores.
The frozen causal controls receive the actual F60 prompt strings, including new lowercase
symbols, without training.

Each arm uses 1000 primary updates and 20 interrupted replay updates, batch eight.
Slot and pointer use identical exposure schedules. Pointer-rehearsal replaces two of eight
examples per update with original F58 training-only examples; this matches update and example
counts but not exact position or response-target counts. It does not continue F58 weights.
All valid F60 operand multisets are separated by panel; withheld compositions are distinct
from training programs. Wording evaluation uses a withheld synthetic template, not independent
human language. Novel operator rejection is tested using familiar lowercase symbols separately
from novel symbols. The word vocabulary is fixed; unknown operator words map to an unknown
token not supervised in the present training curriculum. All three arms fail novel rejection.
Length extrapolation and composition fail substantially, including intermediate length-one
states absent from training. Preserve slot as a narrow control, not a production candidate.

Recurrent inference reuses GRU hidden state, not a transformer KV cache. Timings are short
structured decisions, not language generation throughput. The ledger precharges five fixed
single-runner workloads with 600 CPU seconds each, checks bounded positions and updates,
and persists failed/unresolved reservations. The separate test and audit jobs are not included
in measured child CPU. Real-training and distributed accounting remain disabled/unfinished.

Private review60 adds filtered queues, split counts and reconciliation of separately signed
source decisions verified by the pinned-registry review59 verifier. At least two accept
decisions and no rejected/uncertain item in the same tree are required for its diagnostic
candidate count. Missing decisions remain pending. This is not corpus admission, source-rights
clearance, reviewer identity verification, or an authenticated multi-user application. No
genuine approvals or keys are supplied. The original real pilot remains context256,
maximum four arms, 6000 updates each, 24000 primary updates, 49152000 positions and 43200
CPU seconds. No production model, auth, billing, iOS or scheduled worker changes.
