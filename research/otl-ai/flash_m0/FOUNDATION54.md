# Foundation54: context feasibility and training readiness

The original M0 code, Nano disposition and Flash training charter remain unchanged.
Foundation54 does not authorize real training, select a tokenizer, extend the pilot context,
or admit any corpus or final evaluation records. It performs no neural optimizer updates.

## Reproduction

- `hier54.py`: hierarchical byte merges; fit accepts only the exact 48 F54 synthetic train rows.
  Sixteen other synthetic rows are integration validation only. The manifest freezes the ranked
  merge list and tokenizer identity. The priority-queue encoder is checked against the sequential
  rank-order oracle, including Unicode cases. The repetitive fixtures are not evidence of real
  dialogue quality.
- `context54.py`: CPU-only isolated batch-one probes at 256, 512 and 1024 positions. The
  position embedding prefix and all shared weights match. Forward/backward is exercised without
  updating weights. Measured RSS includes the Python/Torch process and initialization.
- `acquire54.py`: reconstruct the complete Foundation53 pool with pinned source bytes,
  blocked-source manifests, survivor ID commitment and original accounting equality.
  `account54.py` computes exact length histograms using fixed byte, pair and hierarchical
  tokenizers; hierarchical fitting is restricted to synthetic text. It also flags additional
  credential markers, obfuscated email, address-like IPv4 strings, payment-like number strings
  and sensitive topics, and excludes implicated conversation groups. These are conservative
  lexical indicators, not assertions about actual privacy violations or safe content. No raw
  conversation text is retained in the result snapshot. The source revision, hashes, audit code
  and survivor commitments permit controlled local reconstruction for a reviewer.
- `ledger54.py`: new isolated SQLite schema with precharged reservations, checkpoint byte-hash
  and validation-manifest binding, unique observations, aggregate observed child CPU and
  persistent halt state. It does not migrate or reset a live pilot ledger. The only executable
  resource-control probe is a fixed trusted single-process workload under Linux RLIMIT_CPU
  with wait4 accounting and a wall timeout. The probes are simulations, not neural updates.
  No arbitrary command execution or real training launcher is enabled. Distributed locking,
  authenticated approvals, actual training process-tree enforcement, and trustworthy
  checkpoint/metric provenance remain prerequisites.
- `test54.py`: regression coverage for the new tokenizer, accounting and ledger controls.

The proposed real pilot remains limited to four arms, 6000 primary updates per arm, 24000
primary updates in total, 49152000 reserved positions and 43200 reserved CPU seconds.
The ledger continues to enforce context256. If a future approved amendment uses full
batch-eight context512 or context1024, the same position cap reduces the maximum total
full updates to 12000 or 6000, respectively (3000 or 1500 per arm for equal four-arm budgets).
These are upper bounds before replay and CPU reservations, not training authorization.

Real training entrypoint: `python ledger54.py` fails closed. A future implementation must
authenticate independent reviewers, validate the actual approved corpus and final panel,
enforce the original limits with a trusted executor, and preserve immutable evidence.
