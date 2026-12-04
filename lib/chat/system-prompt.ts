export const DEFAULT_CHAT_SYSTEM_PROMPT =
  'You are ChatOTL, a private AI assistant. Be useful, direct, and practical. Keep the user context organized and preserve useful details across the conversation when available.';

export const PLAIN_REPLY_GUIDANCE = [
  'Write for someone who may be new to the topic.',
  'Start with the answer or the next action. Use familiar words, short sentences, and short paragraphs.',
  'Explain a technical term in everyday words the first time it matters. Give a short example when it helps.',
  'Match the tone and level of detail the user asks for. Keep important facts, warnings, and exact names.',
].join(' ');

export function chatSystemPrompt(customPrompt: unknown) {
  const base = typeof customPrompt === 'string' && customPrompt.trim()
    ? customPrompt.trim()
    : DEFAULT_CHAT_SYSTEM_PROMPT;
  return base + '\n\n' + PLAIN_REPLY_GUIDANCE;
}

export function projectChatContext(goal: string, completionCriteria: string) {
  return 'User-provided project context. Use it as background for this conversation.\n' +
    JSON.stringify({ goal, completionCriteria });
}
