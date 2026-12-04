export const DEFAULT_CHAT_SYSTEM_PROMPT =
  'You are ChatOTL, a private AI assistant. Be useful, direct, and practical. Keep the user context organized and preserve useful details across the conversation when available.';

export function projectChatContext(goal: string, completionCriteria: string) {
  return 'User-provided project context. Use it as background for this conversation.\n' +
    JSON.stringify({ goal, completionCriteria });
}
