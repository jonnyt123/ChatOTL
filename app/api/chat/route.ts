import { randomUUID } from 'node:crypto';
import { NextResponse } from 'next/server';
import { getDefaultProvider, getNano53PreviewProvider, type ChatMessage } from '@/lib/ai/providers';
import { OTL_NANO53_PREVIEW_MODEL } from '@/lib/ai/models';
import { createClient } from '@/lib/supabase/server';
import { getWebSearchConfig, searchWeb, webSearchContext, WebSearchQuotaError, type WebResult } from '@/lib/chat/web-sources';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { lookupReference } from '@/lib/chat/reference-lookup';
import { isReferencePlugin, readReferenceLookup, REFERENCE_PLUGINS, type ReferenceLookup } from '@/lib/chat/reference-plugins';
import { MAX_PERSONAL_INSTRUCTIONS } from '@/lib/chat/personal-instructions';
import { readChatPreferences } from '@/lib/chat/preferences';
import { chatSystemPrompt, projectChatContext } from '@/lib/chat/system-prompt';
import { completeIdeaDirections, ideaDirectionsPrompt, selectedIdeaTitles, splitIdeaDirections, type IdeaDirection } from '@/lib/chat/idea-directions';
import { isProjectId } from '@/lib/workspaces/project';
import {rankFileChunks, RETRIEVAL_CANDIDATES, boundFileExcerpts } from '@/lib/files/retrieval-ranking';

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

  for (const item of value.slice(-100).reverse()) {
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

  return messages.reverse();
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
    .eq('user_id', userId)
    .eq('status', 'ready');

  if (documentError) throw documentError;
  const documents = (documentRows ?? []) as DocumentRow[];
  if (!documents.length) return '';

  const availableIds = new Set(documents.map(document => document.id));
  const validIds = requestedDocumentIds.filter(id => availableIds.has(id));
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
  let databaseRanked = false;

  if (question) {
    const { data, error } = await supabase.rpc('rank_document_chunks_v1', {
      p_document_ids: validIds,
      p_question: question,
    });
    // App-first rollout is safe while PostgREST has not loaded the new function.
    // Permission, timeout and all other unexpected errors must fail closed.
    if (error && error.code !== 'PGRST202') throw error;
    if (!error) {
      databaseRanked = true;
      chunks = boundFileExcerpts((data ?? []) as ChunkRow[], validIds);
    }
  }

  if (question && !databaseRanked) {
    const { data: searchRows, error: searchError } = await supabase
      .from('document_chunks')
      .select('document_id,chunk_index,content')
      .in('document_id', validIds)
      .eq('user_id', userId)
      .textSearch('search_vector', question, { type: 'websearch', config: 'english' })
      .order('chunk_index', { ascending: true })
      .order('document_id', { ascending: true })
      .limit(RETRIEVAL_CANDIDATES);

    if (searchError) throw searchError;
    chunks = (searchRows ?? []) as ChunkRow[];
  }

  if (!chunks.length) {
    databaseRanked = false;
    const { data: fallbackRows, error: fallbackError } = await supabase
      .from('document_chunks')
      .select('document_id,chunk_index,content')
      .in('document_id', validIds)
      .eq('user_id', userId)
      .order('chunk_index', { ascending: true })
      .order('document_id', { ascending: true })
      .limit(RETRIEVAL_CANDIDATES);

    if (fallbackError) throw fallbackError;
    chunks = (fallbackRows ?? []) as ChunkRow[];
  }

  if (!chunks.length) return '';

  const excerpts = boundFileExcerpts(databaseRanked ? chunks : rankFileChunks(chunks, question, validIds), validIds)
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

const STREAM_HEADERS = {
  'Content-Type': 'application/x-ndjson; charset=utf-8',
  'Cache-Control': 'no-cache, no-transform',
  'X-Content-Type-Options': 'nosniff',
};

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

    const body: unknown = await request.json().catch(() => null);
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      return NextResponse.json({ error: 'Expected a JSON object.' }, { status: 400 });
    }
    const { conversationId: rawId, messages: rawMessages, documentIds: rawDocumentIds,
      model: rawModel, temperature, webSearch, workspaceId, referencePlugin, ideaDirectionMessageId, replyId } = body as Record<string, unknown>;
    const conversationId = typeof rawId === 'string' ? rawId : '';
    const messages = sanitizeMessages(rawMessages);
    const documentIds = sanitizeDocumentIds(rawDocumentIds);

    if (!conversationId) {
      return NextResponse.json({ error: 'A conversation ID is required.' }, { status: 400 });
    }

    if (!messages.length || messages[messages.length - 1].role !== 'user') {
      return NextResponse.json({ error: 'A final user message is required.' }, { status: 400 });
    }

    if (webSearch !== undefined && typeof webSearch !== 'boolean') {
      return NextResponse.json({ error: 'Invalid web search selection.' }, { status: 400 });
    }
    if (replyId !== undefined &&
        (typeof replyId !== 'string' || !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(replyId))) {
      return NextResponse.json({ error: 'Invalid reply identifier.' }, { status: 400 });
    }

    if (temperature !== undefined &&
        (typeof temperature !== 'number' || !Number.isFinite(temperature) || temperature < 0 || temperature > 2)) {
      return NextResponse.json({ error: 'Temperature must be between 0 and 2.' }, { status: 400 });
    }

    const { data: conversation, error: conversationError } = await supabase
      .from('conversations')
      .select('id,model,system_prompt')
      .eq('id', conversationId)
      .single();

    if (conversationError || !conversation) {
      return NextResponse.json({ error: 'Conversation not found.' }, { status: 404 });
    }

    const savedReplyId = typeof replyId === 'string' ? replyId : undefined;
    const userId = user.id;
    const streaming = request.headers.get('accept')?.includes('application/x-ndjson');
    async function findSavedReply(id: string) {
      const { data, error } = await supabase.from('messages')
        .select('id,role,content,created_at,model,metadata')
        .eq('id', id).eq('conversation_id', conversationId).eq('user_id', userId)
        .eq('role', 'assistant').maybeSingle();
      if (error) throw error;
      return data;
    }

    if (savedReplyId) {
      const saved = await findSavedReply(savedReplyId);
      if (saved) {
        return streaming
          ? new Response(JSON.stringify({ type: 'done', message: saved }) + '\n', { headers: STREAM_HEADERS })
          : NextResponse.json({ message: saved });
      }
    }

    const searchConfig = webSearch === true ? getWebSearchConfig(process.env) : null;
    if (webSearch === true && !searchConfig) {
      return NextResponse.json({ error: 'Web Search is currently unavailable.' }, { status: 503 });
    }

    let lookup: ReferenceLookup | null = null;
    if (referencePlugin !== undefined) {
      const selection = referencePlugin as { id?: unknown; input?: unknown } | null;
      if (webSearch === true || !isReferencePlugin(selection?.id)) {
        return NextResponse.json({ error: 'Choose one lookup plugin per message.' }, { status: 400 });
      }
      lookup = readReferenceLookup(selection.id, selection.input);
      if (!lookup) return NextResponse.json({ error: REFERENCE_PLUGINS[selection.id].inputError }, { status: 400 });
    }

    let previousIdeaTitles: string[] | undefined;
    if (ideaDirectionMessageId !== undefined) {
      if (!isProjectId(ideaDirectionMessageId)) {
        return NextResponse.json({ error: 'Choose a saved idea direction.' }, { status: 400 });
      }
      const { data: selected, error: selectedError } = await supabase.from('messages')
        .select('content,metadata').eq('id', ideaDirectionMessageId).eq('conversation_id', conversationId)
        .eq('user_id', user.id).eq('role', 'user').maybeSingle();
      if (selectedError) throw selectedError;
      previousIdeaTitles = selectedIdeaTitles(selected?.metadata);
      if (!previousIdeaTitles || selected?.content !== latestUserContent(messages)) {
        return NextResponse.json({ error: 'Choose a saved idea direction.' }, { status: 400 });
      }
    }

    const requestedModel = typeof rawModel === 'string' && rawModel.trim() ? rawModel.trim() : null;
    const allowedModels = new Set(['deepseek-chat', 'deepseek-reasoner', OTL_NANO53_PREVIEW_MODEL]);
    if (process.env.AI_MODEL) allowedModels.add(process.env.AI_MODEL);
    const model = requestedModel ?? conversation.model ?? 'deepseek-chat';
    if (!allowedModels.has(model)) {
      return NextResponse.json({ error: 'Unsupported AI model.' }, { status: 400 });
    }
    const systemPrompt = chatSystemPrompt(conversation.system_prompt);

    const fileContext = await buildFileContext(
      supabase,
      conversationId,
      user.id,
      documentIds,
      messages,
    );

    const providerMessages: ChatMessage[] = [{ role: 'system', content: systemPrompt }];
    const { data: preferences, error: preferencesError } = await readChatPreferences(supabase, user.id);
    if (preferencesError) throw preferencesError;
    const personalInstructions = typeof preferences?.system_instructions === 'string'
      ? preferences.system_instructions.trim().slice(0, MAX_PERSONAL_INSTRUCTIONS) : '';
    if (personalInstructions) {
      providerMessages.push({ role: 'system', content: 'Saved preferences from the user. For style and format, the current request takes priority.\n' + personalInstructions });
    }
    if (fileContext) providerMessages.push({ role: 'system', content: fileContext });
    if (workspaceId !== undefined) {
      if (!getPluginAvailability().workspaces || !isProjectId(workspaceId)) {
        return NextResponse.json({ error: 'This project workspace is unavailable.' }, { status: 404 });
      }
      const { data: workspace, error: workspaceError } = await supabase.from('project_workspaces')
        .select('goal,completion_criteria').eq('id', workspaceId).eq('conversation_id', conversationId)
        .eq('user_id', user.id).maybeSingle();
      if (workspaceError) throw workspaceError;
      if (!workspace) return NextResponse.json({ error: 'Project workspace not found.' }, { status: 404 });
      providerMessages.push({
        role: 'system',
        content: projectChatContext(workspace.goal, workspace.completion_criteria),
      });
    }

    const candidateProvider = model === OTL_NANO53_PREVIEW_MODEL
      ? getNano53PreviewProvider()
      : getDefaultProvider();

    // Nano53 is opt-in and fails closed: never silently send its requests to
    // DeepSeek, and never charge a message credit while its service is absent.
    if (!candidateProvider) {
      return NextResponse.json({
        error: 'OTL Nano53 Preview is not connected yet. A trained Nano53 checkpoint and private inference service must be configured before it can reply. No message credit was used.',
      }, { status: 503 });
    }
    const provider = candidateProvider;

    // Validate model selection, document access and AI configuration before
    // charging the user a message credit for the request.
    if (request.signal.aborted) return new Response(null, { status: 499 });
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

    if (request.signal.aborted) return new Response(null, { status: 499 });
    let results: WebResult[] = [];
    if (searchConfig) {
      try {
        results = await searchWeb(latestUserContent(messages), searchConfig, request.signal);
      } catch (error) {
        if (request.signal.aborted) return new Response(null, { status: 499 });
        if (error instanceof WebSearchQuotaError) {
          return NextResponse.json({ error: 'Web Search has reached its usage limit. Turn it off to send a regular chat.' }, { status: 429 });
        }
        console.error('[ChatOTL] Web search request failed:', error instanceof Error ? error.name : 'unknown');
        return NextResponse.json({ error: 'Web Search is temporarily unavailable. Turn it off to send a regular chat.' }, { status: 502 });
      }
      if (!results.length) {
        return NextResponse.json({ error: 'Web Search found no usable sources. Try a different question or turn it off.' }, { status: 422 });
      }
      providerMessages.push({ role: 'system', content: webSearchContext(results) });
    }

    if (lookup) {
      const label = REFERENCE_PLUGINS[lookup.id].label;
      try {
        results = await lookupReference(lookup, request.signal);
      } catch (error) {
        if (request.signal.aborted) return new Response(null, { status: 499 });
        console.error('[ChatOTL] Reference lookup failed:', lookup.id, error instanceof Error ? error.name : 'unknown');
        return NextResponse.json({ error: label + ' is temporarily unavailable. Try again or choose Regular chat.' }, { status: 502 });
      }
      if (!results.length) {
        return NextResponse.json({ error: label + ' found no results for that lookup.' }, { status: 422 });
      }
      providerMessages.push({ role: 'system', content: webSearchContext(results, label.toUpperCase() + ' RESULTS') });
    }

    const sources = results.map(({ title, url }) => ({ title, url }));
    const ideaButtons = model === OTL_NANO53_PREVIEW_MODEL || preferences?.chat_idea_buttons === false
      ? null : ideaDirectionsPrompt(randomUUID(), previousIdeaTitles);
    if (ideaButtons) providerMessages.push({ role: 'system', content: ideaButtons.prompt });
    providerMessages.push(...messages);
    const completion = { messages: providerMessages, model, temperature, signal: request.signal };
    function completeDirections(content: string, directions: IdeaDirection[], signal: AbortSignal) {
      if (!ideaButtons || !previousIdeaTitles) return directions;
      return completeIdeaDirections({
        provider, model, previousTitles: previousIdeaTitles, directions, signal,
        selectedRequest: latestUserContent(messages), finishedReply: content,
      });
    }

    async function saveAssistantMessage(content: string, directions: IdeaDirection[]) {
      const metadata = {
        ...(sources.length ? { web_sources: sources } : {}),
        ...(directions.length ? {
          idea_directions: directions,
          ...(previousIdeaTitles ? { idea_continuation: true } : {}),
        } : {}),
        ...(lookup ? { reference_plugin: lookup.id } : {}),
      };
      const { data: assistantMessage, error: insertError } = await supabase
        .from('messages')
        .insert({
          ...(savedReplyId ? { id: savedReplyId } : {}),
          conversation_id: conversationId,
          user_id: userId,
          role: 'assistant',
          content,
          model,
          ...(Object.keys(metadata).length ? { metadata } : {}),
        })
        .select('id,role,content,created_at,model,metadata')
        .single();

      if (savedReplyId && insertError?.code === '23505') {
        const saved = await findSavedReply(savedReplyId);
        if (saved) return saved;
      }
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
      return assistantMessage;
    }

    if (streaming) {
      const encoder = new TextEncoder();
      const cancellation = new AbortController();
      const signal = AbortSignal.any([request.signal, cancellation.signal]);
      const stream = new ReadableStream<Uint8Array>({
        async start(controller) {
          const emit = (value: unknown) => {
            if (!cancellation.signal.aborted) {
              controller.enqueue(encoder.encode(JSON.stringify(value) + '\n'));
            }
          };
          let content = '';
          let length = 0;
          let savingReply = false;
          const splitter = splitIdeaDirections(ideaButtons?.marker ?? null);
          try {
            for await (const token of provider.streamChatCompletion({ ...completion, signal })) {
              length += token.length;
              if (length > 250_000) throw new Error('Response exceeded the size limit.');
              const text = splitter.push(token);
              content += text;
              if (text) emit({ type: 'delta', text });
            }
            signal.throwIfAborted();
            const { tail, directions } = splitter.finish();
            content += tail;
            if (!content.trim()) throw new Error('AI provider returned an empty response.');
            if (tail) emit({ type: 'delta', text: tail });
            const choices = await completeDirections(content, directions, signal);
            signal.throwIfAborted();
            savingReply = true;
            const assistantMessage = await saveAssistantMessage(content, choices);
            emit({ type: 'done', message: assistantMessage, quota });
          } catch (error) {
            if (signal.aborted) return;
            console.error('[ChatOTL] Streaming chat failed:', error);
            emit({
              type: 'error',
              debugCode: savingReply ? 'CHAT_STREAM_SAVE' : 'CHAT_STREAM_PROVIDER',
              error: savingReply
                ? 'Could not confirm the reply was saved. Reopen this chat to check.'
                : 'Response failed. Please retry.',
              retryable: Boolean(savedReplyId) || !savingReply,
            });
          } finally {
            if (!cancellation.signal.aborted) controller.close();
          }
        },
        cancel() {
          cancellation.abort();
        },
      });
      return new Response(stream, { headers: STREAM_HEADERS });
    }

    const reply = await provider.createChatCompletion(completion);
    if (reply.length > 250_000) throw new Error('Response exceeded the size limit.');
    const splitter = splitIdeaDirections(ideaButtons?.marker ?? null);
    const text = splitter.push(reply);
    const { tail, directions } = splitter.finish();
    if (!(text + tail).trim()) throw new Error('AI provider returned an empty response.');

    const content = text + tail;
    const choices = await completeDirections(content, directions, request.signal);
    request.signal.throwIfAborted();
    const assistantMessage = await saveAssistantMessage(content, choices);
    return NextResponse.json({ message: assistantMessage, quota });
  } catch (error) {
    if (request.signal.aborted) return new Response(null, { status: 499 });
    console.error('[ChatOTL] Chat request failed:', error);
    return NextResponse.json({ error: 'Chat request failed. Please try again.' }, { status: 500 });
  }
}
