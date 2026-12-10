'use client';

import { Fragment, memo, useMemo, useState } from 'react';
import { Check, Copy } from 'lucide-react';
import { replyBlocks, replyInline } from '@/lib/chat/reply-markdown';

function InlineText({ text }: { text: string }) {
  return <>{replyInline(text).map((token, i) => {
    if (token.type === 'code') return <code key={i}>{token.text}</code>;
    if (token.type === 'strong') return <strong key={i}>{token.text}</strong>;
    if (token.type === 'emphasis') return <em key={i}>{token.text}</em>;
    if (token.type === 'link') return <a key={i} href={token.href} target="_blank" rel="noopener noreferrer nofollow">{token.text}</a>;
    return <Fragment key={i}>{token.text}</Fragment>;
  })}</>;
}

function CodeBlock({ text, language }: { text: string; language: string }) {
  const [result, setResult] = useState('');
  async function copy() {
    try { await navigator.clipboard.writeText(text); setResult('Code copied.'); }
    catch { setResult('Clipboard unavailable. Select the code to copy it.'); }
  }
  return <div className="reply-code">
    <div className="reply-code-header">
      <span>{language || 'Code'}</span>
      <button type="button" onClick={() => void copy()} aria-label="Copy code">{result === 'Code copied.' ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}{result === 'Code copied.' ? 'Copied' : 'Copy'}</button>
    </div>
    <pre tabIndex={0} aria-label={language ? language + ' code' : 'Code block'}><code>{text}</code></pre>
    <span role="status" className={result.startsWith('Clipboard') ? 'reply-code-status' : 'sr-only'}>{result}</span>
  </div>;
}

export default memo(function ReplyContent({ content }: { content: string }) {
  const blocks = useMemo(() => replyBlocks(content), [content]);
  if (content.length > 64_000) return <p className="reply-paragraph">{content}</p>;
  return <>{blocks.map((block, i) => {
    if (block.type === 'code') return <CodeBlock key={i} text={block.text} language={block.language} />;
    if (block.type === 'heading') {
      const Tag = block.level === 1 ? 'h2' : block.level === 2 ? 'h3' : 'h4';
      return <Tag key={i} className="reply-heading"><InlineText text={block.text} /></Tag>;
    }
    if (block.type === 'list') {
      const items = block.items.map((item, j) => <li key={j}><InlineText text={item} /></li>);
      return block.ordered ? <ol key={i} start={block.start} className="reply-list">{items}</ol> : <ul key={i} className="reply-list">{items}</ul>;
    }
    if (block.type === 'table') return <div key={i} className="reply-table" role="region" tabIndex={0} aria-label="Response table">
      <table>
        <thead><tr>{block.headers.map((header, j) => <th key={j} scope="col" style={{ textAlign: block.alignment[j] ?? 'left' }}><InlineText text={header} /></th>)}</tr></thead>
        <tbody>{block.rows.map((row, j) => <tr key={j}>{row.map((cell, k) => <td key={k} style={{ textAlign: block.alignment[k] ?? 'left' }}><InlineText text={cell} /></td>)}</tr>)}</tbody>
      </table>
    </div>;
    if (block.type === 'quote') return <blockquote key={i} className="reply-quote"><InlineText text={block.text} /></blockquote>;
    return <p key={i} className="reply-paragraph"><InlineText text={block.text} /></p>;
  })}</>;
});
