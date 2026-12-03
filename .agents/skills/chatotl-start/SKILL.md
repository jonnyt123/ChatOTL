---
name: chatotl-start
description: Use when starting a ChatOTL development session, resuming a handoff, or continuing ChatOTL without a specified next change.
---

# Start or resume ChatOTL development

Deliver a verified change that helps users, then move to the next worthwhile change while time and scope allow.

1. **Establish the current state.** Confirm the checkout is `jonnyt123/ChatOTL` and inspect its branch, working tree, and diff. Preserve the user's changes and use an isolated branch or worktree when edits could overlap. Compare the latest `main`, relevant open PRs and their checks, and the deployed revision when release status matters. If the local environment is unavailable, inspect the repository and CI through GitHub.
2. **Choose what to finish.** Use the user's latest goal, reproducible failures, and gaps between the live product and its claims. Prioritize sign-in, chat reliability, data and account integrity, and payment correctness before cosmetic work. Choose changes with a clear acceptance check. If a dependency blocks one feature, record what would unblock it and continue with independent work. Reassess after each verified change and batch only work that belongs in the same review.
3. **Implement and verify.** Reuse existing paths, exercise the behavior through its normal entry point, and add a regression check when the existing suite would miss the bug. Use Node 22 and the locked dependencies. Run relevant checks from [CI](../../../.github/workflows/ci.yml), including the desktop and mobile smoke checks for UI or auth work. For a PR, verify checks on the final commit. Distinguish fixture coverage, preview checks, and live verification.
4. **Leave a usable handoff.** Put reviewable changes in the relevant draft PR or open one when needed. Record the user-visible outcome, final commit, checks and links, remaining blockers, and the single best next action in the PR. Carry out the release steps when the user authorizes a release. Keep provider-dependent features gated until the relevant live or sandbox check passes. For paid checkout, use the [isolated Stripe QA runbook](../../../docs/STRIPE_TEST_MODE_QA.md).

If a payment connector is unavailable and a chat bug is reproducible, finish and verify the chat fix. Record the billing dependency in the handoff, then pick the next independent issue that can be completed and verified.
