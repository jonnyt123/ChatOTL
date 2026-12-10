/** Display-only Markdown subset. No raw HTML, executable URLs or remote images. */
export type Inline =
  | { type: 'text' | 'strong' | 'emphasis' | 'code'; text: string }
  | { type: 'link'; text: string; href: string };
type TableAlignment = 'left' | 'center' | 'right' | null;
export type ReplyBlock =
  | { type: 'paragraph' | 'quote'; text: string }
  | { type: 'heading'; level: number; text: string }
  | { type: 'code'; language: string; text: string }
  | { type: 'list'; ordered: boolean; start: number; items: string[] }
  | { type: 'table'; headers: string[]; alignment: TableAlignment[]; rows: string[][] };

export function safeReplyLink(value: string): string | null {
  if (!/^https?:\/\//i.test(value) || /[\s\u0000-\u001f\u007f\\]/.test(value) || value.length > 2048) return null;
  try {
    const url = new URL(value);
    return url.username || url.password ? null : url.href;
  } catch { return null; }
}

export function replyInline(text: string): Inline[] {
  const result: Inline[] = [];
  const tokens = /\x60([^\x60\r\n]{1,2048})\x60|\*\*([^*\r\n]{1,2048})\*\*|__([^_\r\n]{1,2048})__|\*([^*\r\n]{1,2048})\*|\[([^\]\r\n]{1,256})\]\(([^)\r\n]{1,2048})\)/g;
  let offset = 0;
  for (const match of text.matchAll(tokens)) {
    const i = match.index ?? 0;
    if (i > offset) result.push({ type: 'text', text: text.slice(offset, i) });
    if (match[1] !== undefined) result.push({ type: 'code', text: match[1] });
    else if (match[2] !== undefined || match[3] !== undefined) result.push({ type: 'strong', text: match[2] ?? match[3] });
    else if (match[4] !== undefined) result.push({ type: 'emphasis', text: match[4] });
    else {
      const href = safeReplyLink(match[6]);
      // Markdown images remain literal instead of making remote requests.
      result.push(href && text[i - 1] !== '!' ? { type: 'link', text: match[5], href } : { type: 'text', text: match[0] });
    }
    offset = i + match[0].length;
  }
  if (offset < text.length) result.push({ type: 'text', text: text.slice(offset) });
  return result;
}

// Conservative pipe-table subset: explicit outer pipes and equal column counts.
// Preserve malformed/ambiguous lines as ordinary text rather than dropping cells.
function tableCells(line: string): string[] | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith('|') || !trimmed.endsWith('|') || trimmed.endsWith('\\|')) return null;
  const cells: string[] = [];
  let cell = '';
  for (let i = 1; i < trimmed.length - 1; i++) {
    const char = trimmed[i];
    if (char === '\\' && trimmed[i + 1] === '|') {
      cell += '|'; i++;
    } else if (char === '|') {
      cells.push(cell.trim()); cell = '';
    } else {
      cell += char;
    }
  }
  cells.push(cell.trim());
  return cells.length >= 2 && cells.length <= 16 ? cells : null;
}

function tableAlignment(cells: string[]): TableAlignment[] | null {
  if (!cells.every(cell => /^:?-{3,}:?$/.test(cell))) return null;
  return cells.map(cell => cell.endsWith(':') ? (cell.startsWith(':') ? 'center' : 'right') : cell.startsWith(':') ? 'left' : null);
}

export function replyBlocks(content: string): ReplyBlock[] {
  // Never truncate a reply; avoid excessive parsing for unusually large text.
  if (content.length > 64_000) return [{ type: 'paragraph', text: content }];
  const lines = content.replace(/\r\n/g, '\n').split('\n');
  const result: ReplyBlock[] = [];
  const listItem = /^(?: {0,3})(?:([-+*])|(\d{1,6})[.)]) +(.+)$/;
  let paragraph: string[] = [];
  const flush = () => {
    if (paragraph.length) result.push({ type: 'paragraph', text: paragraph.join('\n') });
    paragraph = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = /^ {0,3}(\x60{3,}|~{3,}) *([a-zA-Z0-9_+#.-]{0,40}) *$/.exec(line);
    if (fence) {
      flush();
      const body: string[] = [];
      while (++i < lines.length) {
        const close = /^ {0,3}(\x60{3,}|~{3,}) *$/.exec(lines[i]);
        if (close && close[1][0] === fence[1][0] && close[1].length >= fence[1].length) break;
        body.push(lines[i]);
      }
      result.push({ type: 'code', language: fence[2], text: body.join('\n') });
      continue;
    }
    const headers = line.includes('|') ? tableCells(line) : null;
    const separators = headers && i + 1 < lines.length ? tableCells(lines[i + 1]) : null;
    const alignment = separators && separators.length === headers?.length ? tableAlignment(separators) : null;
    if (headers && alignment && headers.every(Boolean)) {
      const rows: string[][] = [];
      let next = i + 2;
      while (next < lines.length) {
        const row = tableCells(lines[next]);
        if (!row || row.length !== headers.length) break;
        rows.push(row); next++;
      }
      if (rows.length) {
        flush();
        result.push({ type: 'table', headers, alignment, rows });
        i = next - 1;
        continue;
      }
    }
    const heading = /^ {0,3}(#{1,6}) +(.+)$/.exec(line);
    if (heading) { flush(); result.push({ type: 'heading', level: heading[1].length, text: heading[2] }); continue; }
    const item = listItem.exec(line);
    if (item) {
      flush();
      const ordered = !!item[2];
      const items = [item[3]];
      while (i + 1 < lines.length) {
        const next = listItem.exec(lines[i + 1]);
        if (!next || !!next[2] !== ordered) break;
        items.push(next[3]); i++;
      }
      result.push({ type: 'list', ordered, start: ordered ? Number(item[2]) : 1, items });
      continue;
    }
    if (/^ {0,3}> ?/.test(line)) {
      flush();
      const quote = [line.replace(/^ {0,3}> ?/, '')];
      while (i + 1 < lines.length && /^ {0,3}> ?/.test(lines[i + 1])) quote.push(lines[++i].replace(/^ {0,3}> ?/, ''));
      result.push({ type: 'quote', text: quote.join('\n') }); continue;
    }
    if (!line.trim()) flush();
    else paragraph.push(line);
  }
  flush();
  return result;
}
