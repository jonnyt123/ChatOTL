import { NextResponse } from 'next/server';
import { createClient } from '@/lib/supabase/server';
import { webSourcesFromMetadata } from '@/lib/chat/web-sources';

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MAX_BRANCH_MESSAGES = 200;
const MAX_BRANCH_CHARACTERS = 2_000_000;

export async function POST(request: Request) {
  try {
    const supabase = await createClient();
    const { data: { user }, error: authError } = await supabase.auth.getUser();
    if (authError || !user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

    const body = await request.json().catch(() => null);
    const { conversationId, messageId } = (body ?? {}) as Record<string, unknown>;
    if (typeof conversationId !== 'string' || !UUID.test(conversationId) ||
        typeof messageId !== 'string' || !UUID.test(messageId)) {
      return NextResponse.json({ error: 'Choose a reply to branch from.' }, { status: 400 });
    }

    const { data: source, error: sourceError } = await supabase.from('conversations')
      .select('title,model,system_prompt').eq('id', conversationId).eq('user_id', user.id).maybeSingle();
    if (sourceError) throw sourceError;
    if (!source) return NextResponse.json({ error: 'Conversation not found.' }, { status: 404 });

    const { data: target, error: targetError } = await supabase.from('messages')
      .select('id,created_at').eq('id', messageId).eq('conversation_id', conversationId)
      .eq('user_id', user.id).eq('role', 'assistant').maybeSingle();
    if (targetError) throw targetError;
    if (!target) return NextResponse.json({ error: 'Reply not found.' }, { status: 404 });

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

    const title = `Branch: ${source.title || 'New chat'}`.slice(0, 100);
    const { data: branch, error: createError } = await supabase.from('conversations')
      .insert({ user_id: user.id, title, model: source.model, system_prompt: source.system_prompt })
      .select('id,title,model,updated_at').single();
    if (createError || !branch) throw createError ?? new Error('Conversation creation failed.');

    // A separate request copies the messages. Remove the new conversation if copying fails.
    try {
      const newest = Date.now() - prefix.length;
      const { error: copyError } = await supabase.from('messages').insert(prefix.map((message, index) => ({
        conversation_id: branch.id,
        user_id: user.id,
        role: message.role,
        content: message.content,
        model: message.model,
        created_at: new Date(newest + index).toISOString(),
        metadata: { web_sources: webSourcesFromMetadata(message.metadata) },
      })));
      if (copyError) throw copyError;
    } catch (error) {
      const { error: cleanupError } = await supabase.from('conversations').delete()
        .eq('id', branch.id).eq('user_id', user.id);
      if (cleanupError) console.error('[ChatOTL] Branch cleanup failed:', cleanupError.code);
      throw error;
    }
    return NextResponse.json({ conversation: branch }, { status: 201 });
  } catch {
    return NextResponse.json({ error: 'Could not branch this conversation. Please try again.' }, { status: 500 });
  }
}
