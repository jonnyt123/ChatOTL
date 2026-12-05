// Optional provider smoke check. Runs only in Vercel Preview and uses no workspace data.
const key = process.env.DEEPSEEK_WORKSPACE_API_KEY?.trim();
if (process.env.VERCEL_ENV !== 'preview' || !key) {
  console.error('Workspace model smoke check needs a Vercel Preview with its dedicated DeepSeek key.');
  process.exitCode = 1;
} else {
  await Promise.all([['deepseek-flash', 'low'], ['deepseek-v4-pro', 'high']].map(async ([model, effort]) => {
    try {
      const response = await fetch('https://api.deepseek.com/v1/chat/completions', {
        method: 'POST',
        headers: { Authorization: 'Bearer ' + key, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model, reasoning_effort: effort, max_tokens: 700,
          response_format: { type: 'json_object' },
          messages: [
            { role: 'system', content: 'Return a JSON object with the single property ok set to true.' },
            { role: 'user', content: 'Run the synthetic JSON availability check.' },
          ],
        }),
        redirect: 'error',
        signal: AbortSignal.timeout(30_000),
      });
      if (!response.ok) {
        await response.body?.cancel().catch(() => {});
        console.error('Workspace model smoke check', model, 'HTTP', response.status);
        process.exitCode = 1;
        return;
      }
      const data = await response.json();
      const choice = data.choices?.[0];
      if (choice?.finish_reason !== 'stop' || JSON.parse(choice?.message?.content ?? 'null')?.ok !== true) {
        throw new Error('Invalid smoke response');
      }
      console.log('Workspace model smoke check', model, 'PASS');
    } catch {
      console.error('Workspace model smoke check', model, 'could not verify a JSON response');
      process.exitCode = 1;
    }
  }));
}
