import { fileURLToPath } from 'node:url';

const ORIGIN = 'https://www.chatotl.com';

export async function checkProductionWorkspace(request = fetch) {
  const probes = [
    { name: 'capabilities', path: '/api/plugins', status: 200, pass: data =>
      data?.workspaces === true && data?.collaborativeRuns === true && data?.backgroundRuns === true },
    { name: 'anonymous_workspace_denied', path: '/api/workspaces', status: 401, pass: () => true },
    { name: 'live_checkout_disabled', path: '/api/billing/checkout', status: 200, pass: data => data?.enabled === false },
  ];
  const results = [];
  for (const probe of probes) {
    try {
      const response = await request(ORIGIN + probe.path, {
        method: 'GET', redirect: 'error', cache: 'no-store', signal: AbortSignal.timeout(10000),
      });
      const data = await response.json().catch(() => null);
      results.push({ name: probe.name, status: response.status, passed: response.status === probe.status && probe.pass(data) });
    } catch {
      results.push({ name: probe.name, status: null, passed: false });
    }
  }
  return { ok: results.every(result => result.passed), results };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const result = await checkProductionWorkspace();
  console.log(JSON.stringify(result, null, 2));
  if (!result.ok) process.exitCode = 1;
}
