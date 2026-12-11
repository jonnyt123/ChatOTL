import { NextResponse } from 'next/server';
import { createClient } from '@/lib/supabase/server';
import { createDirectionPrompt, ideaDirectionsFromMetadata } from '@/lib/chat/idea-directions';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { referencePluginFromMetadata } from '@/lib/chat/reference-plugins';
import { DEFAULT_CHAT_SYSTEM_PROMPT, projectChatContext } from '@/lib/chat/system-prompt';
import { webSourcesFromMetadata } from '@/lib/chat/web-sources';
import { readRevision, readRevisionDocumentIds, MAX_REVISION_TEXT } from '@/lib/chat/conversation-management';

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MAX_BRANCH_MESSAGES = 200;
const MAX_BRANCH_CHARACTERS = 2_000_000;

export async function POST(request: Request) {
  try {
    const supabase = await createClient();
    const { data: { user }, error: authError } = await supabase.auth.getUser();
    if (authError || !user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

    const body = await request.json().catch(() => null);
    const { conversationId, messageId, directionIndex, revisionMode, revisionText, revisionDocumentIds } = (body ?? {}) as Record<string, unknown>;
    const wantsRevision = revisionMode !== undefined || revisionText !== undefined;
    const revision = wantsRevision ? readRevision(revisionMode, revisionText) : null;
    const documentIds = readRevisionDocumentIds(revisionDocumentIds);
    if (!documentIds || (revisionDocumentIds !== undefined && !revision)) {
      return NextResponse.json({ error: 'Choose up to eight distinct saved files for a revision.' }, { status: 400 });
    }
    if (wantsRevision && (!revision || directionIndex !== undefined)) {
      return NextResponse.json({ error: 'Choose a valid text revision or regeneration.' }, { status: 400 });
    }
    if (directionIndex !== undefined &&
        (typeof directionIndex !== 'number' || !Number.isInteger(directionIndex) || directionIndex < 0 || directionIndex > 2)) {
      return NextResponse.json({ error: 'Choose one of the saved directions.' }, { status: 400 });
    }
    if (typeof conversationId !== 'string' || !UUID.test(conversationId) ||
        typeof messageId !== 'string' || !UUID.test(messageId)) {
      return NextResponse.json({ error: 'Choose a reply to branch from.' }, { status: 400 });
    }

    const { data: source, error: sourceError } = await supabase.from('conversations')
      .select('title,model,system_prompt').eq('id', conversationId).eq('user_id', user.id).maybeSingle();
    if (sourceError) throw sourceError;
    if (!source) return NextResponse.json({ error: 'Conversation not found.' }, { status: 404 });

    const { data: target, error: targetError } = await supabase.from('messages')
      .select('id,created_at,metadata').eq('id', messageId).eq('conversation_id', conversationId)
      .eq('user_id', user.id).eq('role', revision ? 'user' : 'assistant').maybeSingle();
    if (targetError) throw targetError;
    if (!target) return NextResponse.json({ error: 'Reply not found.' }, { status: 404 });

    const directions = ideaDirectionsFromMetadata(target.metadata);
    const direction = directionIndex === undefined ? null : directions[directionIndex];
    if (directionIndex !== undefined && !direction) {
      return NextResponse.json({ error: 'This reply has no saved direction at that position.' }, { status: 404 });
    }

    const { data, error: readError } = await supabase.from('messages')
      .select('id,role,content,model,metadata')
      .eq('conversation_id', conversationId).eq('user_id', user.id)
      .in('role', ['user', 'assistant']).lte('created_at', target.created_at)
      .order('created_at', { ascending: true }).order('id', { ascending: true }).limit(MAX_BRANCH_MESSAGES);
    if (readError) throw readError;
    const history = data ?? [];
    const end = history.findIndex((message) => message.id === target.id);
    const prefix = end === -1 ? [] : history.slice(0, end + 1);
    if (end === -1 || prefix.reduce((sum, message) => sum + message.content.length, 0) > MAX_BRANCH_CHARACTERS) {
      return NextResponse.json({
        error: 'This branch is too large. Choose an earlier reply to branch from.',
      }, { status: 422 });
    }

    const originalPrompt = prefix.at(-1)?.content;
    if (revision && (!originalPrompt?.trim() || originalPrompt.length > MAX_REVISION_TEXT)) {
      return NextResponse.json({ error: 'This message is too large to revise.' }, { status: 422 });
    }
    if (revision?.mode === 'edit' && revision.text === originalPrompt?.trim()) {
      return NextResponse.json({ error: 'Change the message before creating a revised chat.' }, { status: 400 });
    }
    if (revision && prefix.reduce((sum, message) => sum + message.content.length, 0) -
      (originalPrompt?.length ?? 0) + (revision.text ?? originalPrompt ?? '').length > MAX_BRANCH_CHARACTERS) {
      return NextResponse.json({ error: 'This revision is too large.' }, { status: 422 });
    }
    // Verify all requested files before creating any conversation or message rows.
    if (documentIds.length) {
      const { data: ownedFiles, error: fileError } = await supabase.from('documents').select('id')
        .in('id', documentIds).eq('user_id', user.id).eq('status', 'ready');
      if (fileError) throw fileError;
      const available = new Set((ownedFiles ?? []).map(file => file.id));
      if (documentIds.some(id => !available.has(id))) {
        return NextResponse.json({ error: 'One or more selected files are unavailable. Update your selection and try again.' }, { status: 422 });
      }
    }
    const title = direction ? `Idea: ${direction.title}` :
      `${revision?.mode === 'edit' ? 'Edited' : revision ? 'Regenerated' : 'Branch'}: ${source.title || 'New chat'}`.slice(0, 100);
    let systemPrompt = source.system_prompt;
    if (direction && getPluginAvailability().workspaces) {
      const { data: workspace, error } = await supabase.from('project_workspaces')
        .select('goal,completion_criteria').eq('conversation_id', conversationId).eq('user_id', user.id).maybeSingle();
      if (error) throw error;
      if (workspace) systemPrompt = (systemPrompt?.trim() || DEFAULT_CHAT_SYSTEM_PROMPT) +
        '\n\n' + projectChatContext(workspace.goal, workspace.completion_criteria);
    }
    const { data: branch, error: createError } = await supabase.from('conversations')
      .insert({ user_id: user.id, title, model: source.model, system_prompt: systemPrompt })
      .select('id,title,model,updated_at').single();
    if (createError || !branch) throw createError ?? new Error('Conversation creation failed.');

    // Save the chosen request with the copied history. Remove the new branch if the insert fails.
    try {
      const newest = Date.now() - prefix.length;
      const copied = prefix.map((message, index) => ({
        conversation_id: branch.id,
        user_id: user.id,
        role: message.role,
        content: revision?.mode === 'edit' && index === prefix.length - 1 ? revision.text! : message.content,
        model: message.model,
        created_at: new Date(newest + index).toISOString(),
        metadata: {
          web_sources: webSourcesFromMetadata(message.metadata),
          reference_plugin: referencePluginFromMetadata(message.metadata),
        },
      }));
      const rows = direction ? [...copied, {
        conversation_id: branch.id,
        user_id: user.id,
        role: 'user',
        content: createDirectionPrompt(direction),
        model: source.model,
        created_at: new Date(newest + prefix.length).toISOString(),
        metadata: {
          previous_idea_titles: directions.map(({ title }) => title),
          idea_source: { conversationId, replyId: target.id },
        },
      }] : copied;
      const insert = supabase.from('messages').insert(rows);
      const continueReply = Boolean(direction || revision);
      const { error: copyError, data: saved } = continueReply
        ? await insert.select('id,role,content,created_at,model,metadata')
        : await insert;
      if (copyError) throw copyError;
      if (continueReply && saved?.length !== rows.length) throw new Error('Direction branch was not saved in full.');
      if (documentIds.length) {
        const { error: linkError } = await supabase.from('conversation_documents').insert(documentIds.map(documentId => ({
          conversation_id: branch.id, document_id: documentId, user_id: user.id,
        })));
        if (linkError) throw linkError;
      }
      const messages = saved?.sort((first, second) => Date.parse(first.created_at) - Date.parse(second.created_at));
      return NextResponse.json({ conversation: branch, ...(continueReply ? { messages } : {}), ...(revision ? { documentIds } : {}) }, { status: 201 });
    } catch (error) {
      const { error: cleanupError } = await supabase.from('conversations').delete()
        .eq('id', branch.id).eq('user_id', user.id);
      if (cleanupError) console.error('[ChatOTL] Branch cleanup failed:', cleanupError.code);
      throw error;
    }
  } catch {
    return NextResponse.json({ error: 'Could not branch this conversation. Please try again.' }, { status: 500 });
  }
}
