# Foundation57: cached inference and private source review

This milestone uses independently initialized synthetic Flash models only. No optimizer updates, external base weights, real-data tokenizer fitting, or training admission.

## Inference

Run the pinned CPU environment in .github/workflows/flash57.yml, then:

    python -m unittest -v test57.py test56.py test55.py test54.py test_model.py
    python infer57.py /tmp/flash57-new-output

cache57 implements batch-one CPU FP32 preallocated key/value storage with absolute positions and offset-correct causal masking for chunked prefill. Single-token decode attends all past keys. Overflow is rejected; no sliding-window or implicit truncation. Each session owns its cache. Cached and full-prefix comparisons use identical model initialization and 32 forced next-token decisions starting at context minus 32. Timings are median of three warmed repetitions. Free greedy decoding is measured separately and can terminate early; forced decisions/sec is not generated language throughput. Peak RSS includes model initialization and quantized serialization/reload where applicable. Native dynamic INT8 uses x86 linear layers only, with floating-point embedding, tied output, normalization, attention and cache. Quantization controls measure synthetic NLL and argmax agreement, not language quality. A native mode that fails cache or quantization comparison is rejected rather than promoted. No weights are retained or distributed.

## Persistent accounting

ledger57 extends existing Ledger54 transactions without resetting any prior counts. Inference reservations charge CPU only, never invent optimizer updates or training positions. Each fixed child is precharged 60 CPU seconds, runs under an inherited hard CPU limit and bounded wall timeout, and records actual wait4 CPU. Reopening the same ledger preserves reservations and observed CPU; unresolved work blocks further execution. The experiment uses a new isolated temporary ledger, not an active real-pilot ledger. This is a fixed single-process threaded execution boundary, not cgroup-level arbitrary descendant isolation. No authentic review or production authorization is implied.

## Private corpus review

acquire57 replays the pinned Foundation54 source acquisition and full mechanical screening against immutable exclusion material. It must reproduce the prior survivor IDs and accounting before creating a private index. The local private index has mode 0600 inside a 0700 directory; it contains source IDs, tree IDs, split, prompt and response hashes and byte counts, and null decisions/reasons. Reviewers use the pinned source locally to inspect text. The CI private index and raw downloaded text are temporary, never pushed. Only the review commitment, counts and source manifests are retained. To reproduce privately, run the same acquisition command from the workflow with a new local private working directory, umask 077, and verified immutable input snapshots. Do not commit, share, or upload the index or conversation text. Review rights, privacy, suitability and source provenance independently; re-quarantine implicated trees before any approval. No reviewer identity or decision was supplied.

Real training remains disabled. Original context256 charter and all resource ceilings remain unchanged. Nano stays archived; no changes to production DeepSeek, authentication, billing, iOS or scheduled workers.
