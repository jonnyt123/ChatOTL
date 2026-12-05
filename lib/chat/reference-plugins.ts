export const REFERENCE_PLUGINS = {
  wikipedia: {
    provider: 'Wikipedia',
    label: 'Wikipedia',
    description: 'Look up a topic in English Wikipedia and cite the articles.',
    inputLabel: 'Wikipedia topic',
    example: 'Toronto',
    inputError: 'Enter a Wikipedia topic up to 120 characters.',
  },
  github: {
    provider: 'GitHub',
    label: 'GitHub',
    description: 'Read a public repository and its README.',
    inputLabel: 'Public GitHub repository',
    example: 'vercel/next.js',
    inputError: 'Enter a public repository as owner/repo or a GitHub repository URL.',
  },
  currency: {
    provider: 'Frankfurter',
    label: 'Currency Converter',
    description: 'Convert an amount using published, dated exchange rates.',
    inputLabel: 'Currency conversion',
    example: '100 USD to CAD',
    inputError: 'Enter an amount and two different currency codes, such as 100 USD to CAD.',
  },
} as const;

export type ReferencePluginId = keyof typeof REFERENCE_PLUGINS;
export const REFERENCE_PLUGIN_IDS = Object.keys(REFERENCE_PLUGINS) as ReferencePluginId[];

export type ReferenceLookup =
  | { id: 'wikipedia'; topic: string }
  | { id: 'github'; repository: string }
  | { id: 'currency'; amount: number; base: string; quote: string };

export function isReferencePlugin(value: unknown): value is ReferencePluginId {
  return typeof value === 'string' && Object.hasOwn(REFERENCE_PLUGINS, value);
}

export function readReferenceLookup(id: ReferencePluginId, value: unknown): ReferenceLookup | null {
  if (typeof value !== 'string' || value.length > 250) return null;
  const input = value.trim();
  if (!input || /[\u0000-\u001f\u007f]/.test(input)) return null;
  if (id === 'wikipedia') {
    return input.length <= 120 ? { id, topic: input.replace(/ +/g, ' ') } : null;
  }
  if (id === 'github') {
    const match = input.match(/^(?:https:\/\/github\.com\/)?([a-z\d](?:[a-z\d-]{0,38}))\/([a-z\d_.-]{1,100})\/?$/i);
    if (!match || match[2] === '.' || match[2] === '..') return null;
    return { id, repository: `${match[1]}/${match[2]}` };
  }

  const match = input.match(/^(\d{1,13}(?:\.\d{1,6})?)\s+([a-z]{3})\s+(?:to|in)\s+([a-z]{3})$/i);
  if (!match) return null;
  const amount = Number(match[1]);
  const base = match[2].toUpperCase();
  const quote = match[3].toUpperCase();
  return amount <= 1_000_000_000_000 && base !== quote ? { id, amount, base, quote } : null;
}

export function referencePluginFromMetadata(metadata: unknown): ReferencePluginId | undefined {
  const id = (metadata as { reference_plugin?: unknown } | null)?.reference_plugin;
  return isReferencePlugin(id) ? id : undefined;
}
