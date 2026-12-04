import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { randomUUID } from 'node:crypto';

if (process.env.VERCEL_ENV !== 'preview' || !process.env.DEEPSEEK_API_KEY || !process.env.DEEPSEEK_WORKSPACE_API_KEY) {
  throw new Error('Run this synthetic check on Vercel Preview with Chat and Workspace DeepSeek keys.');
}
process.env.AI_BASE_URL = 'https://api.deepseek.com';

const root = new URL('../', import.meta.url);
const aliases = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith('@/')) return nextResolve(new URL(specifier.slice(2) + '.ts', root).href, context);
    return nextResolve(specifier, context);
  },
});
try {
  const { getDefaultProvider } = await import('../lib/ai/providers.ts');
  const { ideaDirectionsPrompt, splitIdeaDirections } = await import('../lib/chat/idea-directions.ts');
  const { chatSystemPrompt } = await import('../lib/chat/system-prompt.ts');
  const { runDeepSeekProjectStep } = await import('../lib/workspaces/deepseek-runner.ts');
  const provider = getDefaultProvider();

  const probes = await Promise.allSettled([
    (async () => {
      const { marker, prompt } = ideaDirectionsPrompt(randomUUID());
      const splitter = splitIdeaDirections(marker);
      let visible = '';
      for await (const token of provider.streamChatCompletion({
        model: 'deepseek-chat',
        messages: [
          { role: 'system', content: chatSystemPrompt(null) },
          { role: 'system', content: 'Saved preferences from the user. For style and format, the current request takes priority.\nUsually open with a friendly greeting.' },
          { role: 'system', content: prompt },
          { role: 'user', content: 'Brainstorm a name for a neighborhood book swap. Reply with exactly one JSON object with the key name and a string value. Return only the JSON object.' },
        ],
      })) visible += splitter.push(token);
      const { tail, directions } = splitter.finish();
      const answer = JSON.parse(visible + tail);
      assert.deepEqual(Object.keys(answer), ['name']);
      assert.ok(typeof answer.name === 'string' && answer.name.trim());
      assert.equal(directions.length, 0);
      console.log('DeepSeek exact output check passed: one JSON object with no greeting or idea options.');
    })(),
    (async () => {
      const answer = await provider.createChatCompletion({
        model: 'deepseek-chat',
        messages: [
          { role: 'system', content: chatSystemPrompt(null) },
          { role: 'user', content: 'What is a browser cache, and when should I clear it?' },
        ],
      });
      assert.match(answer, /cache/i);
      assert.match(answer, /clear/i);
      console.log('DeepSeek plain-language chat sample: ' + JSON.stringify(answer.slice(0, 500)));
    })(),
    (async () => {
      const step = await runDeepSeekProjectStep({
        plan: 'pro', steps: [],
        brief: {
          title: 'Neighborhood book swap',
          goal: 'Plan a neighborhood book swap. Make a short guide named README.md for first-time organizers.',
          criteria: 'Include when, where, and how to bring books. Leave dates and locations open for the organizer.',
          requiredFiles: ['README.md'],
        },
      }, process.env.DEEPSEEK_WORKSPACE_API_KEY, AbortSignal.timeout(42_000));
      assert.ok(step.files?.some(({ path, content }) => path === 'README.md' && content.trim()));
      assert.equal(step.directions?.length, 3);
      const titles = step.directions.map(({ title }) => title);
      assert.ok(titles.every((title) => !/^(create|make|build|write|add|design)\s/i.test(title)),
        'Direction titles should read naturally after the Create label.');
      console.log('DeepSeek plain-language workspace sample: ' + JSON.stringify(step.summary.slice(0, 500)));
      console.log('DeepSeek plain-language direction labels: ' + JSON.stringify(titles));
    })(),
  ]);
  const errors = probes.flatMap((result) => result.status === 'rejected' ? [result.reason.message] : []);
  if (errors.length) throw new Error(errors.join('\n'));
} finally {
  aliases.deregister();
}
