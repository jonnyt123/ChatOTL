# Foundation61 — complete-domain primitive execution and learned instruction routing

Synthetic research only; Nano remains archived, and real conversational training remains disabled.

## Reproduce
Use the pinned CPU environment and immutable F60 parent artifacts from the workflows:

    python -m unittest -v test61.py test60.py test59.py test58.py test57.py test56.py test54.py test_model.py
    python run61.py /verified/f60/learning-output /new/f61-output /new/f61-ledger.sqlite
    python verify61.py /verified/f60/learning-output /verified/f61-output /new/audit.json

All four arms initialize independently. Three recurrent specialists share the same training
sample schedule; the fourth is a byte-level instruction classifier with a separate corpus of
original synthetic templates. Each arm has 1000 primary updates and 20 interrupted replay
updates, logical batch eight. Complete primitive training covers lengths one through eight.
Fresh evaluation groups exclude all F60 and adapted archive operand multisets case-insensitively.
Length-one group availability is limited, so not every held-out panel contains every length;
the experiments are not exhaustive over all possible strings. No archived holdout trains a model.
The specialists see structured instruction and length, not the identities of the operands.
Unknown-word token supervision teaches rejection of out-of-vocabulary operator words, not
unrestricted semantic rejection.

The direct models are trained on bare primitive names and reject examples, not composition
programs or polite wrappers. Explicit sequential composition invokes learned primitives
on intermediate strings. All three execute the 168 new composition cases correctly with this
orchestration, but direct unseen composition remains 85/168 for each. The slot model is the
preferred bounded primitive control: exact fresh112/112, unseen symbols120/120, rejection192/192,
archived F60 long inputs160/160. Archived wrapped wording regresses to zero direct exact
answers in all three arms; retain F60 for this interface. These are synthetic diagnostics,
not a broad qualification.

The learned byte classifier sees only raw instruction text, with no synonym lookup at runtime.
Operand extraction requires the strict colon/comma syntax and explicit plus-delimited
programs. The classifier learns five labels (four operations plus rejection). It attains
20/24 held-out wording, 6/12 held-out synonyms and 15/24 novel unsupported instructions.
The slot-based routed pipeline returns 20/24,7/12,15/24 exact responses respectively.
An incorrect route can coincidentally produce the right answer; routing scores must therefore
be retained separately. The 168 composed requests use familiar primitive names with unseen
program combinations; they are not natural-language reasoning tests. Reject general routing
promotion and do not deploy the system.

GRU recurrent state caching is not transformer KV caching. All three agree on 360 forced
argmax decisions and 96 greedy sequences; the slot passes the fixed 2e-5 maximum logit
tolerance, pointer and relative pointer do not. Only slot is retained as a cached control.
Reported throughput refers to structured decisions. The fixed six-workload SQLite ledger
reserves CPU before each child, preserves unresolved work and measures actual child CPU;
the separate audit and tests are outside its total. Position counts include padded instruction
and structured operand/output slots or padded classifier bytes, not LM tokens.

Review61 adds private tree navigation and receipts binding exact signed packet bytes,
index/registry pins and verified reconciliation summaries. Receipts are recomputed against
the original signed evidence, not independent signatures or proof of reviewer identity.
No genuine enrollment, source rights clearance or approvals are created.

Original real pilot remains context256, max four arms, 6000 updates each, 24000 primary
updates, 49152000 positions and 43200 CPU seconds. Distributed accounting remains outstanding.
No production, billing, auth, iOS or scheduled-worker changes.
