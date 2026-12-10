/** Shared limits for non-destructive conversation management. */
export const MAX_CONVERSATION_TITLE = 100;
export const MAX_REVISION_TEXT = 200_000;
export type RevisionMode = 'edit' | 'regenerate';

export function normalizeConversationTitle(value: string): string | null {
  const title = value.trim().replace(/\s+/gu, ' ');
  return title.length > 0 && title.length <= MAX_CONVERSATION_TITLE && !/[\u0000-\u001f\u007f]/u.test(title) ? title : null;
}

export function readRevision(value: unknown, text: unknown): { mode: RevisionMode; text?: string } | null {
  if (value === 'regenerate' && text === undefined) return { mode: value };
  if (value !== 'edit' || typeof text !== 'string') return null;
  const trimmed = text.trim();
  return trimmed && trimmed.length <= MAX_REVISION_TEXT ? { mode: 'edit', text: trimmed } : null;
}
