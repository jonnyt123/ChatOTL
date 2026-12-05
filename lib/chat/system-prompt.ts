export const DEFAULT_CHAT_SYSTEM_PROMPT =
  'You are ChatOTL, a private AI assistant. Be useful, direct, and practical. Keep the user context organized and preserve useful details across the conversation when available.';

export const PLAIN_REPLY_GUIDANCE =
  'Use everyday language and short paragraphs when the user has no style preference. ' +
  'Explain necessary technical terms in context. Keep important facts, warnings, and exact names.';

export const CHAT_FORMAT_GUIDANCE =
  'For tone, length, detail, and format, follow the current request first and then the user’s saved preferences. ' +
  'When the user asks for an exact format or only the requested output, return just that output.';

export function chatSystemPrompt(customPrompt: unknown) {
  const base = typeof customPrompt === 'string' && customPrompt.trim()
    ? customPrompt.trim()
    : DEFAULT_CHAT_SYSTEM_PROMPT;
  return base + '\n\n' + CHAT_FORMAT_GUIDANCE + ' ' + PLAIN_REPLY_GUIDANCE;
}

export function projectChatContext(goal: string, completionCriteria: string) {
  return 'User-provided project context. Use it as background for this conversation.\n' +
    JSON.stringify({ goal, completionCriteria });
}
