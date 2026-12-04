# DeepSeek workspace runner

Project runs generate review notes and named project files when appropriate. Each step keeps unchanged files and applies explicit file updates and removals. Download ZIP includes the last saved project files under `project/` and the review notes in `WORKSPACE-REVIEW.md`. They stop at a draft for user review, a fixed step budget, a pause, or an error. Review is a model recommendation. Users review and test the artifact before marking the workspace complete. Choose Continue from draft to start a new bounded run with the last saved files and optional review feedback. The current plan and daily run limits still apply.

- Pro uses `deepseek-flash` with up to three attempts per run and two new runs per rolling 24 hours.
- Unlimited uses `deepseek-v4-pro` with up to five attempts per run and three new runs per rolling 24 hours.
- Each scheduler tick claims at most one step. An expired claim or temporary provider failure counts toward the attempt budget. DeepSeek rate limits and outages defer a retry, respecting its Retry-After delay within 24 hours. Saved drafts remain available. Pausing prevents new steps and can discard output from a request already in flight. End run closes the run and frees the workspace for a new one. It keeps saved drafts and ignores a late result from an in-flight request.
- Web Search uses the existing workspace connection only after opt-in at start. When opted in, the first step can send up to 400 characters of the goal to Brave Search. The runner sends the brief and working draft to DeepSeek. Project runs do not execute generated code or modify external services.

## Isolated preview

Apply all workspace migrations to a separate test database. Set `PROJECT_WORKSPACES_ENABLED=true` and `PROJECT_RUNNER_ENABLED=true` on the isolated deployment. Save the dedicated key as the sensitive server variable `DEEPSEEK_WORKSPACE_API_KEY`. Set a random `CRON_SECRET` of 16 or more characters. Call `GET /api/workspace-runner` from a scheduler with `Authorization: Bearer <CRON_SECRET>`. A Vercel Cron schedule can call the same endpoint and uses that variable automatically. Configure the schedule separately so deployment does not change the Vercel plan or launch unattended runs.

Verify a disposable paid account can start a run, get multiple saved steps after leaving the page, pause, resume, and review the result. Verify Free users cannot start and that a downgraded user cannot claim their next step. Check usage in DeepSeek before exposing the feature. Keep the runner flags disabled on production until this is verified.
