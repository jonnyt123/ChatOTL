/** Ephemeral per-account, per-conversation text drafts. No persistence or network I/O. */
export type ConversationDrafts = Readonly<Record<string, string>>;
export function conversationDraftKey(userId: string | null, conversationId: string | null) {
  return JSON.stringify([userId, conversationId]);
}
export function readConversationDraft(drafts: ConversationDrafts, key: string) {
  return drafts[key] ?? '';
}
export function writeConversationDraft(drafts: ConversationDrafts, key: string, value: string): ConversationDrafts {
  if (readConversationDraft(drafts,key) === value) return drafts;
  if (value) return { ...drafts, [key]: value };
  const next = { ...drafts }; delete next[key]; return next;
}
export function moveConversationDraft(drafts: ConversationDrafts, from: string, to: string): ConversationDrafts {
  if (from === to) return drafts;
  const value = readConversationDraft(drafts,from);
  if (!value) return drafts;
  return writeConversationDraft(writeConversationDraft(drafts,to,value),from,'');
}
/** Move drafts typed before the authenticated owner finished loading into that account's namespace. */
export function rekeyConversationDrafts(drafts: ConversationDrafts, fromUserId: string | null, toUserId: string): ConversationDrafts {
  if (fromUserId === toUserId) return drafts;
  // Authenticated-account drafts must never be moved to a different account.
  if (fromUserId !== null) return {};
  const next: Record<string, string> = {};
  for (const [key, value] of Object.entries(drafts)) {
    let parsed: unknown;
    try { parsed = JSON.parse(key); } catch { next[key] = value; continue; }
    if (Array.isArray(parsed) && parsed.length === 2 && parsed[0] === fromUserId && (typeof parsed[1] === 'string' || parsed[1] === null)) {
      next[conversationDraftKey(toUserId, parsed[1])] = value;
    } else {
      next[key] = value;
    }
  }
  return next;
}

