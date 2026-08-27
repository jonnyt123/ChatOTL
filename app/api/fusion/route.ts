import { NextResponse } from 'next/server';
import { getDefaultProvider } from '@/lib/ai/providers';
import { createClient } from '@/lib/supabase/server';

const DEFAULT_SYSTEM_PROMPT =
  'You are ChatOTL, a private AI assistant. Be useful, direct, and practical. Keep the user context organized and preserve useful details across the conversation when available.';

type ConversationRow = {
  id: string;
  title: string;
  model: string | null;
};

type SourceMessage = {
  conversation_id: string;
  role: string;
  content: string;
  created_at: string;
};

function compactTitle(titles: string[]) {
  const joined = titles.slice(0, 3).join(' + ');
  const title = `Fusion: ${joined || 'combined context'}`;
  return title.length > 78 ? `${title.slice(0, 75)}…` : title;
}

export async function POST(request: Request) {
  try {
    const supabase = await createClient();
    const {
      data: { user },
    } = await supabase.auth.getUser();

    if (!user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

    const body = await request.json();
    const requested = Array.isArray(body.sourceConversationIds)
      ? body.sourceConversationIds.filter((id: unknown): id is string => typeof id === 'string' && Boolean(id))
      : [];
    const sourceIds = [...new Set(requested)].slice(0, 5);

    if (sourceIds.length < 2) {
      return NextResponse.json({ error: 'Select at least two conversations to combine.' }, { status: 400 });
    }

    const { data: conversations, error: conversationError } = await supabase
      .from('conversations')
      .select('id,title,model')
      .in('id', sourceIds)
      .eq('archived', false);

    if (conversationError) throw conversationError;
    const sources = (conversations ?? []) as ConversationRow[];

    if (sources.length !== sourceIds.length) {
      return NextResponse.json({ error: 'One or more selected conversations are unavailable.' }, { status: 404 });
    }

    const { data: messages, error: messagesError } = await supabase
      .from('messages')
      .select('conversation_id,role,content,created_at')
      .in('conversation_id', sourceIds)
      .in('role', ['user', 'assistant'])
      .order('created_at', { ascending: true });

    if (messagesError) throw messagesError;

    const sourceMap = new Map(sources.map((source) => [source.id, source]));
    const transcriptParts: string[] = [];
    let totalCharacters = 0;

    for (const message of (messages ?? []) as SourceMessage[]) {
      const source = sourceMap.get(message.conversation_id);
      if (!source) continue;
      const sourceTag = message.conversation_id.slice(0, 8);
      const line = `[source:${sourceTag} | ${source.title}] ${message.role.toUpperCase()}: ${message.content.trim()}`;
      if (!line.trim()) continue;
      if (totalCharacters + line.length > 120_000) break;
      transcriptParts.push(line);
      totalCharacters += line.length;
    }

    if (!transcriptParts.length) {
      return NextResponse.json({ error: 'The selected conversations do not contain usable messages.' }, { status: 400 });
    }

    const provider = getDefaultProvider();
    const fusedContext = await provider.createChatCompletion({
      model: 'deepseek-chat',
      temperature: 0.25,
      messages: [
        {
          role: 'system',
          content:
            'You are building a durable context packet from multiple conversations. Preserve concrete facts, user preferences, decisions, constraints, unresolved tasks, and useful technical details. Deduplicate repetition. Explicitly identify contradictions instead of silently choosing a side. Every important point must retain a [source:xxxxxxxx] provenance tag from the supplied transcript. Do not invent facts. Return concise Markdown with sections: Key context, Decisions & constraints, Open threads, Conflicts or uncertainty, and Source map.',
        },
        {
          role: 'user',
          content: `Fuse the following conversation history into one reliable context packet:\n\n${transcriptParts.join('\n\n')}`,
        },
      ],
    });

    const title = compactTitle(sources.map((source) => source.title));
    const systemPrompt = `${DEFAULT_SYSTEM_PROMPT}\n\nCONTEXT FUSION PACKET\nThe following context was deliberately combined from earlier user conversations. Treat it as background context, preserve provenance when relevant, and call out conflicts rather than guessing.\n\n${fusedContext}`;

    const { data: conversation, error: createError } = await supabase
      .from('conversations')
      .insert({
        user_id: user.id,
        title,
        model: 'deepseek-chat',
        system_prompt: systemPrompt,
      })
      .select('id,title,model,updated_at')
      .single();

    if (createError || !conversation) {
      throw createError ?? new Error('Could not create the fused conversation.');
    }

    const { data: assistantMessage, error: messageError } = await supabase
      .from('messages')
      .insert({
        conversation_id: conversation.id,
        user_id: user.id,
        role: 'assistant',
        content: `Context Fusion is ready. I combined ${sources.length} conversations into this chat while preserving source tags and conflicts.\n\n${fusedContext}`,
        model: 'deepseek-chat',
      })
      .select('id,role,content,created_at,model')
      .single();

    if (messageError || !assistantMessage) {
      throw messageError ?? new Error('Could not save the fused context message.');
    }

    const { data: fusion, error: fusionError } = await supabase
      .from('context_fusions')
      .insert({
        user_id: user.id,
        conversation_id: conversation.id,
        context_text: fusedContext,
      })
      .select('id')
      .single();

    if (fusionError || !fusion) {
      throw fusionError ?? new Error('Could not save Context Fusion provenance.');
    }

    const { error: sourcesError } = await supabase.from('context_fusion_sources').insert(
      sources.map((source) => ({
        fusion_id: fusion.id,
        source_conversation_id: source.id,
        user_id: user.id,
        source_title: source.title,
      })),
    );

    if (sourcesError) throw sourcesError;

    return NextResponse.json({ conversation, message: assistantMessage, sourceCount: sources.length });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Context Fusion failed.' },
      { status: 500 },
    );
  }
}
