# Foundation56: memory-efficient execution and private item review

Scope: fixed synthetic engineering only. No real-data fitting or admission.

## Reproduction

Use the pinned CPU environment in .github/workflows/flash56.yml:

    python -m unittest -v test56.py test55.py test54.py test_model.py
    python memory56.py /tmp/flash56-new-output

The experiment executes four logical batch-eight updates per arm at context1024
and four replay updates per arm. All modes share identical initialized weights,
fixtures and seeded window-shuffled batch schedule. The four arms use full batch,
microbatch-two accumulation, non-reentrant activation checkpointing, or both.
Right padding is trimmed per microbatch. EOS has the existing weight four and
loss is normalized by the entire logical batch's weighted target denominator.
Clip gradients once per logical update. Record exact executed positions, logical
positions, supervised targets and EOS. First-step gradients and final parameters
and optimizer states are compared against the full-batch control with thresholds
1e-5, 5e-5 and 1e-5 maximum absolute delta, respectively; loss trace threshold
1e-5. These are engineering numerical tolerances, not proof of quality parity.
Within each arm interrupted recovery must be bit-exact. A failed cross-mode
comparison is retained as a rejected alternative, not silently promoted.

Separate processes measure primary and replay peak RSS and CPU. Nine fixed
children (eight training/replay children and one attention diagnostic) each have
120 CPU-second hard limits and 180-second wall timeouts, a combined child upper
bound of 1080 reserved CPU seconds. wait4 captures actual user+system CPU
including worker threads; the parent comparison CPU is measured separately.
This is a bounded synthetic-only workload, not an aggregate arbitrary-process
sandbox or crash-persistent real-pilot ledger. No descendant workloads are
authorized here. The prior ledger remains unchanged. Temporary checkpoints and
gradients are checked and discarded. No weights are distributed.

The default SDPA and math backend diagnostic uses a fixed microbatch-two
logical batch with no optimizer updates. Timing is indicative, not a robust
statistical benchmark. Primary memory figures include runtime and temporary
checkpoint serialization but not the parent comparison or replay process.

## Private signed item review

The existing review55 scope signatures remain required. review56 adds two
distinct evaluation signer bundles covering all 300 item hashes and individual
decisions and reasons, including the full source/panel/charter/execution scope,
registry pin and separately pinned revocation evidence. The revocation snapshot
must match the registry and be current with a maximum one-day lifetime. Real
identity enrollment and revocation pin distribution must occur out of band
through an owner-controlled trust process. No actual identities or private
packets are committed. Tests create temporary fictional keys/decisions only.
A signed assertion is not evidence of actual review or independence; the
verifier remains a local trusted-directory prototype, not a hostile filesystem
or authenticated network service. Source rights and content clearance remain
separate. The real training entrypoint always denies execution.

The original real pilot remains context256, max four arms, 6000 primary updates
per arm, 24000 primary updates total, 49152000 positions and 43200 CPU seconds.
No charter amendment, architecture promotion, Nano updates, production changes,
or extra paid services are authorized.
