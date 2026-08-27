import { NextResponse } from 'next/server';
import { getDefaultProvider, type ChatMessage } from '@/lib/ai/providers';
import { createClient } from '@/lib/supabase/server';

type IncomingMessage = {
  role?: unknown;
  content?: unknown;
};

function sanitizeMessages(value: unknown): ChatMessage[] {
  if (!Array.isArray(value)) return [];

  const messages: ChatMessage[] = [];
  let totalCharacters = 0;

  for (const item of value.slice(-100)) {
    const candidate = item as IncomingMessage;
    if (candidate.role !== 'user' && candidate.role !== 'assistant') continue;
    if (typeof candidate.content !== 'string') continue;

    const content = candidate.content.trim();
    if (!content) continue;

    totalCharacters += content.length;
    if (totalCharacters > 200_000) break;

    messages.push({ role: candidate.role, content });
  }

  return messages;
}

export async function POST(request: Request) {
  try {
    const supabase = await createClient();
    const {
      data: { user },
      error: authError,
    } = await supabase.auth.getUser();

    if (authError || !user) {
      return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });
    }

    const body = await request.json();
    const conversationId = typeof body.conversationId === 'string' ? body.conversationId : '';
    const messages = sanitizeMessages(body.messages);

    if (!conversationId) {
      return NextResponse.json({ error: 'A conversation ID is required.' }, { status: 400 });
    }

    if (!messages.length) {
      return NextResponse.json({ error: 'At least one user or assistant message is required.' }, { status: 400 });
    }

    const { data: conversation, error: conversationError } = await supabase
      .from('conversations')
      .select('id,model,system_prompt')
      .eq('id', conversationId)
      .single();

    if (conversationError || !conversation) {
      return NextResponse.json({ error: 'Conversation not found.' }, { status: 404 });
    }

    const requestedModel = typeof body.model === 'string' && body.model.trim() ? body.model.trim() : null;
    const model = requestedModel ?? conversation.model ?? 'deepseek-chat';
    const systemPrompt =
      typeof conversation.system_prompt === 'string' && conversation.system_prompt.trim()
        ? conversation.system_prompt.trim()
        : 'You are ChatOTL, a private AI assistant. Be useful, direct, and practical. Keep the user context organized and preserve useful details across the conversation when available.';

    const provider = getDefaultProvider();
    const content = await provider.createChatCompletion({
      messages: [{ role: 'system', content: systemPrompt }, ...messages],
      model,
      temperature: typeof body.temperature === 'number' ? body.temperature : undefined,
    });

    const { data: assistantMessage, error: insertError } = await supabase
      .from('messages')
      .insert({
        conversation_id: conversationId,
        user_id: user.id,
        role: 'assistant',
        content,
        model,
      })
      .select('id,role,content,created_at,model')
      .single();

    if (insertError || !assistantMessage) {
      throw insertError ?? new Error('Could not save the assistant response.');
    }

    const { error: updateError } = await supabase
      .from('conversations')
      .update({ updated_at: new Date().toISOString(), model })
      .eq('id', conversationId);

    if (updateError) {
      console.error('[ChatOTL] Could not update conversation timestamp:', updateError.message);
    }

    return NextResponse.json({ message: assistantMessage });
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Unknown server error.';
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
