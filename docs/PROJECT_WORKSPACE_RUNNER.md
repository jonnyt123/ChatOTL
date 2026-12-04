# DeepSeek workspace runner

Project runs generate review notes and named project files when appropriate. Each step keeps unchanged files and applies explicit file updates and removals. Open **Project files** in a saved draft to inspect files or select an earlier snapshot. The viewer identifies added, updated, and removed files and shows previous contents when the comparison snapshot is available. The ZIP download includes the selected step's files under `project/` and the matching notes in `WORKSPACE-REVIEW.md`. They stop at a draft for user review, a fixed step budget, a pause, or an error. Review is a model recommendation. If the workspace lists required files, ChatOTL also checks that every exact path exists and contains non-whitespace text. Each run captures this list at launch. Missing or empty files keep the draft out of review within the existing attempt budget. The workspace and ZIP review notes show each file check. Users review and test the artifact before marking the workspace complete. Choose Continue from draft to start a new bounded run with the last saved files and optional review feedback. To recover an earlier version, select its saved step and choose **Use step for next run**. The new run starts from that step's files and review notes and keeps the source history. The current plan and daily run limits still apply.

- Pro uses `deepseek-flash` with up to three attempts per run and two new runs per rolling 24 hours.
- Unlimited uses `deepseek-v4-pro` with up to five attempts per run and three new runs per rolling 24 hours.
- Run next step and each scheduler tick claim at most one step. Both respect the same retry delay and attempt budget. An expired claim or temporary provider failure counts toward the attempt budget. DeepSeek rate limits and outages defer a retry, respecting its Retry-After delay within 24 hours. Saved drafts remain available. Pausing prevents new steps and can discard output from a request already in flight. End run closes the run and frees the workspace for a new one. It keeps saved drafts and ignores a late result from an in-flight request.
- Web Search uses the existing workspace connection only after opt-in at start. When opted in, the first step can send up to 400 characters of the goal to Brave Search. The runner sends the brief and working draft to DeepSeek. With separate consent on a new run, it also sends up to two 1,500-character excerpts from each of the four most recently attached readable project files. The set is captured when a run starts. Detached or deleted files are skipped, and new attachments require a new run to be included. Project runs do not execute generated code or modify external services.

## CI coverage

CI runs the workspace migrations on disposable PostgreSQL. It signs in through local Supabase Auth and exercises ChatOTL’s Next.js workspace API through local PostgREST with separate owner and Free accounts. The workspace worker uses synthetic DeepSeek responses for this check.

## Isolated preview

Apply all workspace migrations to a separate test database. Set `PROJECT_WORKSPACES_ENABLED=true` and `PROJECT_RUNNER_ENABLED=true` on the isolated deployment. Save the dedicated key as the sensitive server variable `DEEPSEEK_WORKSPACE_API_KEY`. A disposable paid account can start a run and use **Run next step** once a step is eligible.

For unattended runs, set a random `CRON_SECRET` of 16 or more characters and use an independently configured scheduler to call `GET /api/workspace-runner` with `Authorization: Bearer <CRON_SECRET>`.

Verify that a disposable paid account can start a run, advance a step, pause, resume, and review the result. If the isolated deployment uses a scheduler, verify the run saves steps after the user leaves the page. Verify Free users cannot start and that a downgraded user cannot claim their next step. Check usage in DeepSeek before exposing the feature. Keep the runner flags disabled on production until this is verified.
