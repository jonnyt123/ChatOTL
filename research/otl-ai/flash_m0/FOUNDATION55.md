# Foundation55 — batch efficiency and trust controls

The real Flash charter and Nano archive remain unchanged. The new batch benchmark
uses exactly 32 generated ASCII engineering fixtures at each of context 256, 512
and 1024. Each context permits four primary updates and four exact recovery
replay updates, outside the real-data pilot. No source conversation text or
unapproved evaluation prompts are loaded.

## Reproduce

Use the pinned CPU environment from .github/workflows/flash55.yml, then run:

    python -m unittest -v test55.py test54.py test_model.py
    python batch55.py /tmp/flash55-new-output

The benchmark retains optimized causal PyTorch scaled-dot-product attention.
The attention test compares it with an explicit masked-softmax reference.
Right padding is checked for valid-token invariance. Global sorting is an
engineering packing control, not a proposed final training curriculum.
Position counts include actual tensor padding. Benchmark forward/backward
passes are not optimizer exposures. Checkpoints are temporary; the replay
compares model and optimizer tensors and complete loss traces.

The prospective-buckets.json artifact reconstructs length histograms from the
immutable Foundation54 evidence. Each sorted group has at most eight examples,
including the partial tail. No text, training admission or shuffled-bucket
performance claims are implied.

## Private review verification

Use an owner-controlled local directory created by review55.init_private.
It must be mode 0700, files 0600 and owned by the invoking UID. Never commit
real panel text, registry keys or signed review packets to this repository.
The caller supplies a trusted registry SHA256 and exact dataset, survivor,
panel, charter and execution hashes. Ed25519 verification uses OpenSSL.
Each scope-bound attestation includes signer, role, issuance and expiry.
Two different evaluation signer keys, a source reviewer key and an owner
key are required, distinct from panel authors. The tests generate ephemeral
keys and fictional test identities only; no real review approval is generated.
The registry pin must be obtained through independent authenticated enrollment.
A valid signature establishes key possession, not reviewer identity, independence,
truth of the approval or adequate per-prompt/content review. The real gate stays
closed even after structural and signature verification. Per-item review evidence,
revocation and trusted deployment enrollment remain prerequisites.

## Process-tree prototype

tree55 uses a fixed three-process maximum trusted workload. Each process
inherits a one-second hard CPU limit; four CPU seconds are reserved in the
persistent ledger before launch. A Linux subreaper adopts orphaned children,
and wait4 accounts child CPU. A process-group wall timeout cleans up sleeping
orphans. Failures halt the ledger without refunding the reservation. The probe
does not execute untrusted commands, enforce arbitrary descendant trees, or
provide cgroup-level isolation. Real model execution needs a separately
qualified aggregate resource boundary, trusted metric/checkpoint provenance
and authentic data approvals.

The real pilot remains context256, at most four arms, 6000 primary updates
per arm, 24000 total primary updates, 49152000 reserved input positions and
43200 CPU seconds. No changes to production routing, billing, authentication,
iOS, Nano or scheduled workers.
