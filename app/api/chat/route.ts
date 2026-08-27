import { NextResponse } from 'next/server';
import { getDefaultProvider, type ChatMessage } from '@/lib/ai/providers';

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const messages = Array.isArray(body.messages) ? (body.messages as ChatMessage[]) : [];

    if (!messages.length) {
      return NextResponse.json({ error: 'At least one message is required.' }, { status: 400 });
    }

    const provider = getDefaultProvider();
    const content = await provider.createChatCompletion({
      messages: [
        {
          role: 'system',
          content: 'You are ChatOTL, a private AI assistant. Be useful, direct, and practical. Keep the user context organized and preserve useful details across the conversation when available.',
        },
        ...messages,
      ],
      model: typeof body.model === 'string' ? body.model : undefined,
      temperature: typeof body.temperature === 'number' ? body.temperature : undefined,
    });

    return NextResponse.json({ role: 'assistant', content });
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Unknown server error.';
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
