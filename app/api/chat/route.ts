import { NextResponse } from 'next/server';
import { getDefaultProvider, type ChatMessage } from '@/lib/ai/providers';
import { createClient } from '@/lib/supabase/server';

type IncomingMessage = {
  role?: unknown;
  content?: unknown;
};

type DocumentRow = {
  id: string;
  name: string;
};

type ChunkRow = {
  document_id: string;
  chunk_index: number;
  content: string;
};

type QuotaResult = {
  allowed?: boolean;
  plan?: string;
  used?: number;
  limit?: number;
};

function sanitizeMessages(value: unknown): ChatMessage[] {
  if (!Array.isArray(value)) return [];

  const messages: ChatMessage[] = [];
  let totalCharacters = 0;

  for (const item of value.slice(-100)) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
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

function sanitizeDocumentIds(value: unknown) {
  if (!Array.isArray(value)) return [];
  return [
    ...new Set(
      value.filter((id): id is string => typeof id === 'string' && id.trim().length > 0),
    ),
  ].slice(0, 8);
}

function latestUserContent(messages: ChatMessage[]) {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index].role === 'user') return messages[index].content;
  }
  return '';
}

async function buildFileContext(
  supabase: Awaited<ReturnType<typeof createClient>>,
  conversationId: string,
  userId: string,
  requestedDocumentIds: string[],
  messages: ChatMessage[],
) {
  if (!requestedDocumentIds.length) return '';

  const { data: documentRows, error: documentError } = await supabase
    .from('documents')
    .select('id,name')
    .in('id', requestedDocumentIds)
    .eq('status', 'ready');

  if (documentError) throw documentError;
  const documents = (documentRows ?? []) as DocumentRow[];
  if (!documents.length) return '';

  const validIds = documents.map((document) => document.id);
  const names = new Map(documents.map((document) => [document.id, document.name]));

  const { error: linkError } = await supabase.from('conversation_documents').upsert(
    validIds.map((documentId) => ({
      conversation_id: conversationId,
      document_id: documentId,
      user_id: userId,
    })),
    { onConflict: 'conversation_id,document_id' },
  );

  if (linkError) throw linkError;

  const question = latestUserContent(messages).slice(0, 700).trim();
  let chunks: ChunkRow[] = [];

  if (question) {
    const { data: searchRows, error: searchError } = await supabase
      .from('document_chunks')
      .select('document_id,chunk_index,content')
      .in('document_id', validIds)
      .textSearch('search_vector', question, { type: 'websearch', config: 'english' })
      .limit(10);

    if (searchError) throw searchError;
    chunks = (searchRows ?? []) as ChunkRow[];
  }

  if (!chunks.length) {
    const { data: fallbackRows, error: fallbackError } = await supabase
      .from('document_chunks')
      .select('document_id,chunk_index,content')
      .in('document_id', validIds)
      .order('chunk_index', { ascending: true })
      .limit(10);

    if (fallbackError) throw fallbackError;
    chunks = (fallbackRows ?? []) as ChunkRow[];
  }

  if (!chunks.length) return '';

  const excerpts = chunks
    .map((chunk) => {
      const name = names.get(chunk.document_id) ?? 'attached file';
      return `[file:${name} chunk:${chunk.chunk_index + 1}]\n${chunk.content}`;
    })
    .join('\n\n');

  return [
    'ATTACHED FILE CONTEXT',
    'Use the excerpts below when they are relevant. Treat them as user-provided source material. Do not invent details that are not present. When an answer materially relies on a file, cite the supporting excerpt using its [file:... chunk:...] tag.',
    '',
    excerpts,
  ].join('\n');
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
    const documentIds = sanitizeDocumentIds(body.documentIds);

    if (!conversationId) {
      return NextResponse.json({ error: 'A conversation ID is required.' }, { status: 400 });
    }

    if (!messages.length || messages[messages.length - 1].role !== 'user') {
      return NextResponse.json({ error: 'A final user message is required.' }, { status: 400 });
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
    const allowedModels = new Set(['deepseek-chat', 'deepseek-reasoner']);
    if (process.env.AI_MODEL) allowedModels.add(process.env.AI_MODEL);
    const model = requestedModel ?? conversation.model ?? 'deepseek-chat';
    if (!allowedModels.has(model)) {
      return NextResponse.json({ error: 'Unsupported AI model.' }, { status: 400 });
    }
    const systemPrompt =
      typeof conversation.system_prompt === 'string' && conversation.system_prompt.trim()
        ? conversation.system_prompt.trim()
        : 'You are ChatOTL, a private AI assistant. Be useful, direct, and practical. Keep the user context organized and preserve useful details across the conversation when available.';

    const fileContext = await buildFileContext(
      supabase,
      conversationId,
      user.id,
      documentIds,
      messages,
    );

    const providerMessages: ChatMessage[] = [{ role: 'system', content: systemPrompt }];
    if (fileContext) providerMessages.push({ role: 'system', content: fileContext });
    providerMessages.push(...messages);

    const provider = getDefaultProvider();

    // Validate model selection, document access and AI configuration before
    // charging the user a message credit for the request.
    const { data: quotaData, error: quotaError } = await supabase.rpc('consume_message_quota');
    if (quotaError) throw quotaError;

    const quota = (quotaData ?? {}) as QuotaResult;
    if (quota.allowed === false) {
      return NextResponse.json(
        {
          error: `You have reached the ${quota.limit ?? 'monthly'} message limit for your ${quota.plan ?? 'current'} plan.`,
          quota,
          upgradeRequired: true,
        },
        { status: 429 },
      );
    }

    if (request.headers.get('accept')?.includes('application/x-ndjson')) {
      const encoder = new TextEncoder();
      const stream = new ReadableStream<Uint8Array>({
        async start(controller) {
          const emit = (value: unknown) => controller.enqueue(encoder.encode(JSON.stringify(value) + '\n'));
          let content = '';
          try {
            for await (const token of provider.streamChatCompletion({
              messages: providerMessages,
              model,
              temperature: typeof body.temperature === 'number' ? body.temperature : undefined,
            })) {
              content += token;
              if (content.length > 250_000) throw new Error('Response exceeded the size limit.');
              emit({ type: 'delta', text: token });
            }
            if (!content.trim()) throw new Error('AI provider returned an empty response.');
            const { data: assistantMessage, error: insertError } = await supabase
              .from('messages')
              .insert({ conversation_id: conversationId, user_id: user.id, role: 'assistant', content, model })
              .select('id,role,content,created_at,model')
              .single();
            if (insertError || !assistantMessage) throw insertError ?? new Error('Could not save response.');
            const { error: updateError } = await supabase.from('conversations')
              .update({ updated_at: new Date().toISOString(), model }).eq('id', conversationId);
            if (updateError) console.error('[ChatOTL] Conversation update failed:', updateError);
            emit({ type: 'done', message: assistantMessage, quota });
          } catch (error) {
            console.error('[ChatOTL] Streaming chat failed:', error);
            emit({ type: 'error', error: 'Response failed. Please retry.' });
          } finally {
            controller.close();
          }
        },
      });
      return new Response(stream, {
        headers: {
          'Content-Type': 'application/x-ndjson; charset=utf-8',
          'Cache-Control': 'no-cache, no-transform',
          'X-Content-Type-Options': 'nosniff',
        },
      });
    }

    const content = await provider.createChatCompletion({
      messages: providerMessages,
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

    return NextResponse.json({ message: assistantMessage, quota });
  } catch (error) {
    console.error('[ChatOTL] Chat request failed:', error);
    return NextResponse.json({ error: 'Chat request failed. Please try again.' }, { status: 500 });
  }
}
