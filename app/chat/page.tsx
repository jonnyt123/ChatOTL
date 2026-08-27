'use client';

import { FormEvent, useMemo, useState } from 'react';
import Link from 'next/link';
import { ArrowUp, Loader2, Plus, Search, Settings } from 'lucide-react';

type Message = {
  role: 'user' | 'assistant';
  content: string;
};

export default function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  const groupedConversations = useMemo(() => ['New ChatOTL rebuild', 'Context fusion idea', 'File summary test'], []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    const content = input.trim();
    if (!content || isLoading) return;

    const nextMessages: Message[] = [...messages, { role: 'user', content }];
    setMessages(nextMessages);
    setInput('');
    setIsLoading(true);

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: nextMessages }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data?.error ?? 'Chat request failed.');
      }

      setMessages([...nextMessages, { role: 'assistant', content: data.content }]);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Something went wrong.';
      setMessages([...nextMessages, { role: 'assistant', content: `I could not complete that request: ${message}` }]);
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
        <button className="mb-4 flex items-center justify-center gap-2 rounded-2xl bg-cyan-200 px-4 py-3 font-semibold text-slate-950">
          <Plus size={18} /> New chat
        </button>
        <label className="mb-4 flex items-center gap-2 rounded-2xl border border-white/10 px-3 py-2 text-sm text-slate-400">
          <Search size={16} />
          <input className="w-full bg-transparent outline-none" placeholder="Search conversations" />
        </label>
        <div className="space-y-2 text-sm">
          <p className="px-2 text-xs uppercase tracking-wider text-slate-500">Today</p>
          {groupedConversations.map((conversation) => (
            <button key={conversation} className="w-full rounded-2xl px-3 py-2 text-left text-slate-300 hover:bg-white/10">{conversation}</button>
          ))}
        </div>
        <Link href="/settings" className="mt-auto flex items-center gap-2 rounded-2xl px-3 py-2 text-sm text-slate-300 hover:bg-white/10">
          <Settings size={16} /> Settings
        </Link>
      </aside>

      <section className="flex min-w-0 flex-col">
        <header className="flex h-16 items-center justify-between border-b border-white/10 px-5">
          <div>
            <p className="text-sm text-slate-400">Private AI chat</p>
            <h1 className="font-semibold">New conversation</h1>
          </div>
          <span className="rounded-full border border-cyan-300/20 px-3 py-1 text-sm text-cyan-100">deepseek-chat</span>
        </header>

        <div className="chat-scrollbar flex-1 overflow-y-auto px-5 py-6">
          {messages.length === 0 ? (
            <div className="mx-auto flex h-full max-w-2xl flex-col justify-center text-center">
              <h2 className="text-4xl font-semibold tracking-tight">What do you want to accomplish?</h2>
              <p className="mt-4 text-slate-300">Ask anything, attach context later, and keep what turns out to be useful.</p>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-5">
              {messages.map((message, index) => (
                <article key={`${message.role}-${index}`} className={message.role === 'user' ? 'ml-auto max-w-[85%] rounded-3xl bg-cyan-200 p-4 text-slate-950' : 'max-w-[85%] rounded-3xl border border-white/10 bg-white/[.045] p-4 text-slate-100'}>
                  <p className="whitespace-pre-wrap leading-7">{message.content}</p>
                </article>
              ))}
              {isLoading && (
                <div className="flex items-center gap-2 text-sm text-slate-400"><Loader2 className="animate-spin" size={16} /> ChatOTL is thinking…</div>
              )}
            </div>
          )}
        </div>

        <form onSubmit={submit} className="border-t border-white/10 p-4">
          <div className="mx-auto flex max-w-3xl items-end gap-3 rounded-3xl border border-white/10 bg-white/[.045] p-3">
            <textarea value={input} onChange={(event) => setInput(event.target.value)} rows={1} placeholder="Ask ChatOTL anything..." className="max-h-40 min-h-10 flex-1 resize-none bg-transparent px-2 py-2 text-white outline-none placeholder:text-slate-500" />
            <button disabled={isLoading || !input.trim()} className="grid h-10 w-10 place-items-center rounded-2xl bg-cyan-200 text-slate-950 disabled:cursor-not-allowed disabled:opacity-40">
              {isLoading ? <Loader2 className="animate-spin" size={18} /> : <ArrowUp size={18} />}
            </button>
          </div>
        </form>
      </section>
    </main>
  );
}
