import type { ReferenceLookup } from '@/lib/chat/reference-plugins';
import { plainSearchText, type WebResult } from '@/lib/chat/web-sources';

const USER_AGENT = 'ChatOTL/1.0 (https://www.chatotl.com)';
const MAX_JSON_BYTES = 128_000;

async function get(url: URL, signal: AbortSignal, accept = 'application/json') {
  return fetch(url, {
    headers: { Accept: accept, 'User-Agent': USER_AGENT },
    redirect: 'error',
    cache: 'no-store',
    signal,
  });
}

async function readText(response: Response, limit: number, truncate = false) {
  if (!response.body) return '';
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let count = 0;
  let result = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) return result + decoder.decode();
      const remaining = limit - count;
      if (value.byteLength > remaining) {
        if (!truncate) throw new Error('Plugin response was too large.');
        return result + decoder.decode(value.subarray(0, remaining));
      }
      count += value.byteLength;
      result += decoder.decode(value, { stream: true });
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

async function getJson(url: URL, signal: AbortSignal, emptyStatuses: number[] = []): Promise<unknown> {
  const response = await get(url, signal);
  if (!response.ok) {
    await response.body?.cancel().catch(() => undefined);
    if (emptyStatuses.includes(response.status)) return null;
    throw new Error('Plugin provider returned HTTP ' + response.status + '.');
  }
  return JSON.parse(await readText(response, MAX_JSON_BYTES));
}

async function wikipedia(topic: string, signal: AbortSignal): Promise<WebResult[]> {
  const url = new URL('https://en.wikipedia.org/w/api.php');
  url.search = new URLSearchParams({
    action: 'query', generator: 'search', gsrsearch: topic, gsrnamespace: '0', gsrlimit: '3',
    prop: 'extracts', exintro: '1', explaintext: '1', exsentences: '3', exlimit: '3',
    format: 'json', formatversion: '2',
  }).toString();
  const data = await getJson(url, signal) as {
    error?: unknown; query?: { pages?: { pageid?: unknown; title?: unknown; extract?: unknown; index?: number }[] };
  } | null;
  if (data?.error) throw new Error('Wikipedia could not complete the query.');
  const pages = data?.query?.pages;
  if (!Array.isArray(pages)) return [];
  return pages.slice(0, 3).sort((a, b) => (a.index ?? 0) - (b.index ?? 0)).flatMap((page) => {
    const title = plainSearchText(page.title, 160);
    const snippet = plainSearchText(page.extract, 1200);
    return title && snippet && typeof page.pageid === 'number' && Number.isSafeInteger(page.pageid) && page.pageid > 0
      ? [{ title, snippet, url: 'https://en.wikipedia.org/?curid=' + page.pageid }]
      : [];
  });
}

async function github(repository: string, signal: AbortSignal): Promise<WebResult[]> {
  const url = new URL('https://api.github.com/repos/' + repository);
  const data = await getJson(url, signal, [404]) as {
    private?: unknown; description?: unknown; language?: unknown; default_branch?: unknown;
    stargazers_count?: unknown; license?: { spdx_id?: unknown } | null;
  } | null;
  if (!data || data.private !== false) return [];

  const readme = await get(new URL(url.href + '/readme'), signal, 'application/vnd.github.raw+json').catch(() => null);
  let excerpt = '';
  if (readme?.ok) excerpt = (await readText(readme, 6000, true)).trim();
  else await readme?.body?.cancel().catch(() => undefined);

  const details = [
    plainSearchText(data.description, 600),
    'Language: ' + (plainSearchText(data.language, 80) || 'unspecified'),
    'Default branch: ' + (plainSearchText(data.default_branch, 100) || 'unspecified'),
    'License: ' + (plainSearchText(data.license?.spdx_id, 80) || 'unspecified'),
    ...(typeof data.stargazers_count === 'number' ? ['GitHub stars: ' + data.stargazers_count] : []),
    ...(excerpt ? ['README excerpt:\n' + excerpt] : []),
  ].filter(Boolean).join('\n');
  return [{ title: repository + ' on GitHub', url: 'https://github.com/' + repository, snippet: details }];
}

async function currency(lookup: Extract<ReferenceLookup, { id: 'currency' }>, signal: AbortSignal): Promise<WebResult[]> {
  const url = new URL('https://api.frankfurter.dev/v2/rates');
  const { amount, base, quote } = lookup;
  url.search = new URLSearchParams({ base, quotes: quote }).toString();
  const data = await getJson(url, signal, [404, 422]);
  if (!Array.isArray(data)) return [];
  const entry = data.find((item) => item && item.base === base && item.quote === quote);
  if (!entry || typeof entry.rate !== 'number' || !Number.isFinite(entry.rate) || entry.rate <= 0 ||
      typeof entry.date !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(entry.date)) return [];
  const value = amount * entry.rate;
  if (!Number.isFinite(value)) return [];
  const format = new Intl.NumberFormat('en-US', { maximumFractionDigits: 6 });
  return [{
    title: `Frankfurter ${base}/${quote} rate · ${entry.date}`,
    url: url.href,
    snippet: `Conversion from the published ${entry.date} rate: ${format.format(amount)} ${base} = ${format.format(value)} ${quote}. ` +
      `Reference rate: 1 ${base} = ${entry.rate} ${quote}.`,
  }];
}

export async function lookupReference(lookup: ReferenceLookup, signal: AbortSignal): Promise<WebResult[]> {
  const bounded = AbortSignal.any([signal, AbortSignal.timeout(8000)]);
  switch (lookup.id) {
    case 'wikipedia': return wikipedia(lookup.topic, bounded);
    case 'github': return github(lookup.repository, bounded);
    case 'currency': return currency(lookup, bounded);
  }
}
