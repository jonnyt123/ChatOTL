'use client';

import { FormEvent, useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { ArrowUp, Loader2, Plus, Search, Settings } from 'lucide-react';
import { createClient } from '@/lib/supabase/client';

type Conversation = {
  id: string;
  title: string;
  model: string;
  updated_at: string;
};

type Message = {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  created_at: string;
  model?: string | null;
};

function deriveTitle(content: string) {
  const compact = content.replace(/\s+/g, ' ').trim();
  if (!compact) return 'New chat';
  return compact.length > 52 ? `${compact.slice(0, 49)}…` : compact;
}

export default function ChatPage() {
  const router = useRouter();
  const supabase = useMemo(() => createClient(), []);
  const [userId, setUserId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [selectedConversationId, setSelectedConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [search, setSearch] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const filteredConversations = useMemo(() => {
    const query = search.trim().toLowerCase();
    if (!query) return conversations;
    return conversations.filter((conversation) => conversation.title.toLowerCase().includes(query));
  }, [conversations, search]);

  const activeConversation = conversations.find((conversation) => conversation.id === selectedConversationId) ?? null;

  useEffect(() => {
    let cancelled = false;

    async function initialize() {
      const { data, error: userError } = await supabase.auth.getUser();
      if (cancelled) return;
      if (userError || !data.user) {
        router.replace('/auth?next=/chat');
        return;
      }

      setUserId(data.user.id);
      const { data: rows, error: conversationError } = await supabase
        .from('conversations')
        .select('id,title,model,updated_at')
        .eq('archived', false)
        .order('updated_at', { ascending: false })
        .limit(100);

      if (cancelled) return;
      if (conversationError) setError(conversationError.message);
      else setConversations((rows ?? []) as Conversation[]);
      setHistoryLoading(false);
    }

    void initialize();
    return () => {
      cancelled = true;
    };
  }, [router, supabase]);

  async function refreshConversations() {
    const { data, error: conversationError } = await supabase
      .from('conversations')
      .select('id,title,model,updated_at')
      .eq('archived', false)
      .order('updated_at', { ascending: false })
      .limit(100);

    if (conversationError) {
      setError(conversationError.message);
      return;
    }
    setConversations((data ?? []) as Conversation[]);
  }

  async function loadConversation(conversationId: string) {
    if (isLoading) return;
    setHistoryLoading(true);
    setError(null);
    setSelectedConversationId(conversationId);

    const { data, error: messageError } = await supabase
      .from('messages')
      .select('id,role,content,created_at,model')
      .eq('conversation_id', conversationId)
      .order('created_at', { ascending: true });

    if (messageError) {
      setError(messageError.message);
      setMessages([]);
    } else {
      const visible = (data ?? []).filter((message) => message.role === 'user' || message.role === 'assistant') as Message[];
      setMessages(visible);
    }
    setHistoryLoading(false);
  }

  function newChat() {
    if (isLoading) return;
    setSelectedConversationId(null);
    setMessages([]);
    setInput('');
    setError(null);
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    const content = input.trim();
    if (!content || isLoading || !userId) return;

    setIsLoading(true);
    setError(null);
    setInput('');

    try {
      let conversationId = selectedConversationId;

      if (!conversationId) {
        const { data: conversation, error: createConversationError } = await supabase
          .from('conversations')
          .insert({
            user_id: userId,
            title: deriveTitle(content),
            model: 'deepseek-chat',
          })
          .select('id,title,model,updated_at')
          .single();

        if (createConversationError || !conversation) {
          throw createConversationError ?? new Error('Could not create the conversation.');
        }

        conversationId = conversation.id as string;
        setSelectedConversationId(conversationId);
        setConversations((current) => [conversation as Conversation, ...current]);
      }

      const { data: userMessage, error: userMessageError } = await supabase
        .from('messages')
        .insert({
          conversation_id: conversationId,
          user_id: userId,
          role: 'user',
          content,
        })
        .select('id,role,content,created_at,model')
        .single();

      if (userMessageError || !userMessage) {
        throw userMessageError ?? new Error('Could not save your message.');
      }

      const nextMessages: Message[] = [...messages, userMessage as Message];
      setMessages(nextMessages);

      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          conversationId,
          model: activeConversation?.model ?? 'deepseek-chat',
          messages: nextMessages.map(({ role, content: messageContent }) => ({ role, content: messageContent })),
        }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data?.error ?? 'Chat request failed.');
      }

      const assistantMessage = data?.message as Message | undefined;
      if (!assistantMessage?.id || assistantMessage.role !== 'assistant') {
        throw new Error('ChatOTL returned an invalid message response.');
      }

      setMessages([...nextMessages, assistantMessage]);
      await refreshConversations();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Something went wrong.');
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <main className="grid h-screen grid-cols-1 bg-[#080b12] text-white md:grid-cols-[280px_1fr]">
      <aside className="hidden border-r border-white/10 bg-white/[.025] p-4 md:flex md:flex-col">
        <Link href="/" className="mb-5 flex items-center gap-3 font-semibold">
          <span className="grid h-9 w-9 place-items-center rounded-2xl border border-cyan-300/30 bg-cyan-300/10 text-cyan-200">OTL</span>
          ChatOTL
        </Link>

        <button
          type="button"
          onClick={newChat}
          disabled={isLoading}
          className="mb-4 flex items-center justify-center gap-2 rounded-2xl bg-cyan-200 px-4 py-3 font-semibold text-slate-950 disabled:opacity-50"
        >
          <Plus size={18} /> New chat
        </button>

        <label className="mb-4 flex items-center gap-2 rounded-2xl border border-white/10 px-3 py-2 text-sm text-slate-400">
          <Search size={16} />
          <input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            className="w-full bg-transparent outline-none"
            placeholder="Search conversations"
          />
        </label>

        <div className="min-h-0 flex-1 space-y-1 overflow-y-auto text-sm">
          <p className="px-2 pb-1 text-xs uppercase tracking-wider text-slate-500">Conversations</p>
          {historyLoading && conversations.length === 0 ? (
            <p className="px-2 py-3 text-xs text-slate-500">Loading history…</p>
          ) : filteredConversations.length === 0 ? (
            <p className="px-2 py-3 text-xs text-slate-500">No conversations yet.</p>
          ) : (
            filteredConversations.map((conversation) => (
              <button
                key={conversation.id}
                type="button"
                disabled={isLoading}
                onClick={() => void loadConversation(conversation.id)}
                className={`w-full rounded-2xl px-3 py-2 text-left transition ${
                  selectedConversationId === conversation.id
                    ? 'bg-white/10 text-white'
                    : 'text-slate-300 hover:bg-white/5'
                }`}
              >
                <span className="block truncate">{conversation.title}</span>
              </button>
            ))
          )}
        </div>

        <Link href="/settings" className="mt-4 flex items-center gap-2 rounded-2xl px-3 py-2 text-sm text-slate-300 hover:bg-white/10">
          <Settings size={16} /> Settings
        </Link>
      </aside>

      <section className="flex min-w-0 flex-col">
        <header className="flex h-16 items-center justify-between border-b border-white/10 px-5">
          <div className="min-w-0">
            <p className="text-sm text-slate-400">Private AI chat</p>
            <h1 className="truncate font-semibold">{activeConversation?.title ?? 'New conversation'}</h1>
          </div>
          <span className="rounded-full border border-cyan-300/20 px-3 py-1 text-sm text-cyan-100">
            {activeConversation?.model ?? 'deepseek-chat'}
          </span>
        </header>

        <div className="chat-scrollbar flex-1 overflow-y-auto px-5 py-6">
          {historyLoading && selectedConversationId ? (
            <div className="mx-auto flex h-full max-w-2xl items-center justify-center gap-2 text-sm text-slate-400">
              <Loader2 className="animate-spin" size={16} /> Loading conversation…
            </div>
          ) : messages.length === 0 ? (
            <div className="mx-auto flex h-full max-w-2xl flex-col justify-center text-center">
              <h2 className="text-4xl font-semibold tracking-tight">What do you want to accomplish?</h2>
              <p className="mt-4 text-slate-300">Your conversations are saved to your private ChatOTL workspace.</p>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-5">
              {messages.map((message) => (
                <article
                  key={message.id}
                  className={
                    message.role === 'user'
                      ? 'ml-auto max-w-[85%] rounded-3xl bg-cyan-200 p-4 text-slate-950'
                      : 'max-w-[85%] rounded-3xl border border-white/10 bg-white/[.045] p-4 text-slate-100'
                  }
                >
                  <p className="whitespace-pre-wrap leading-7">{message.content}</p>
                </article>
              ))}
              {isLoading && (
                <div className="flex items-center gap-2 text-sm text-slate-400">
                  <Loader2 className="animate-spin" size={16} /> ChatOTL is thinking…
                </div>
              )}
            </div>
          )}
        </div>

        {error && (
          <div className="border-t border-red-300/10 bg-red-300/5 px-5 py-2 text-center text-xs text-red-200">{error}</div>
        )}

        <form onSubmit={submit} className="border-t border-white/10 p-4">
          <div className="mx-auto flex max-w-3xl items-end gap-3 rounded-3xl border border-white/10 bg-white/[.045] p-3">
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              rows={1}
              placeholder="Ask ChatOTL anything..."
              className="max-h-40 min-h-10 flex-1 resize-none bg-transparent px-2 py-2 text-white outline-none placeholder:text-slate-500"
            />
            <button
              disabled={isLoading || !input.trim() || !userId}
              className="grid h-10 w-10 place-items-center rounded-2xl bg-cyan-200 text-slate-950 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {isLoading ? <Loader2 className="animate-spin" size={18} /> : <ArrowUp size={18} />}
            </button>
          </div>
        </form>
      </section>
    </main>
  );
}
