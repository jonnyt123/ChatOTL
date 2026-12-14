# Foundation62 — calibrated instruction classification

Synthetic-only research. Frozen F61 slot and router bytes are verified before use. No real corpus, external pretrained weights, or archived holdout training.

## Reproduce

Use the pinned CPU environment in the F62 workflows, from flash_m0:

    python -m unittest -v test62.py test61.py test60.py test59.py test58.py test57.py test56.py test54.py test_model.py
    python run62.py /verified/f61/learning-output /new/f62-output /new/f62-ledger.sqlite
    python verify62.py /verified/f61/learning-output /verified/f62-output /new/audit.json

Three fresh models: F61 byte CNN architecture, character CNN with bidirectional GRU, and the same sequence model with 25% replacement by original F61 training-only rows. All use 1000 primary updates and 20 replay updates, batch8, padded 64-byte positions. The rehearsal arm does not continue F61 weights. No separately learned symbolic composition module is claimed.

The 614 synthetic instructions are exactly disjoint by case-folded text. New lexical phrase and template families are separately assigned; shared character fragments and words may occur. The validation and fresh test panels contain different phrase families and templates simultaneously, so effects are confounded. Familiar-vocabulary template-only testing is separate. F61 held-out texts are excluded from all training. Some task vocabulary has explicit bounded meanings (swap means reverse, duplicate means copy once), not general semantics. Negations, conflicts and ambiguity map to reject by this restricted contract. This is not an independent human-authored natural-language evaluation.

The fixed threshold grid minimizes 3*(false_accept+wrong_accepted)+false_reject on the 68 validation examples only. Ties prefer higher exact classification then lower threshold. Reject-all is included. Fresh evaluation uses the chosen threshold unchanged. The reject-all baseline is 111/159 fresh exact. Sequence and rehearsal achieve that score by accepting no fresh requests. CNN correctly routes 1/48 valid fresh instructions, as does the calibrated frozen control. All new arms regress archived raw routing (frozen41/60; new25,19,22). No promotion. Future work should use controlled minimal pairs, explicit operator-vs-rejection factorization, balanced coverage and conditional accepted-route metrics; require a minimum valid-route coverage gate selected in advance, not tuned on the frozen F62 panel.

Frozen slot execution uses learned copy positions and EOS, not a hard-coded answer implementation. Operand extraction is explicit colon/comma syntax, not a learned parser. The audit independently reexecutes raw delimiter requests and classifies single versus batched inputs; the original learning evaluation uses separated instruction and operand fields. No new primitive weights or production routing. CPU metrics refer to classifier requests and structured execution, not LLM tokens/s.

The isolated persistent ledger reserves four fixed child workloads with hard CPU caps of 600 seconds each, 3060 updates including replay and 1566720 padded-byte positions. It records actual child CPU and preserves outstanding/failed reservations. Separate tests/audit excluded from this total; distributed aggregate enforcement remains incomplete. No previous real-pilot ledger is reset. Original real training remains fail-closed at context256, maximum four arms, 6000 updates each, 24000 primary updates, 49152000 positions, 43200 CPU seconds.

Review62 adds local split progress and verified receipt summaries using independently pinned signed evidence. No actual enrollment or review was obtained, no real approval is created. Nano snapshot492640 and production DeepSeek/auth/billing/iOS/scheduled workers unchanged.
