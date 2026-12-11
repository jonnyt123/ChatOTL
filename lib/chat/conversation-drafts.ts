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
