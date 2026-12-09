const MAX_EXTRACTED_CHARACTERS = 750_000;

// Move a cut before the high surrogate when it would split a valid pair.
function safeCut(text: string, index: number) {
  const before = text.charCodeAt(index - 1);
  const after = text.charCodeAt(index);
  return before >= 0xd800 && before <= 0xdbff && after >= 0xdc00 && after <= 0xdfff ? index - 1 : index;
}

export function chunkText(input: string) {
  // PostgreSQL text cannot contain NUL. Replace it with a separator rather
  // than joining words; sanitize lone surrogates without altering valid pairs.
  const normalized = input.replace(/\x00/g, ' ')
    .replace(/[\uD800-\uDFFF]/gu, '\uFFFD')
    .replace(/\r\n?/g, '\n').replace(/\n{4,}/g, '\n\n\n').trim();
  const text = normalized.slice(0, safeCut(normalized, MAX_EXTRACTED_CHARACTERS));
  const chunks: string[] = [];
  const chunkSize = 1_800;
  const overlap = 250;

  for (let start = 0; start < text.length && chunks.length < 300;) {
    let end = Math.min(start + chunkSize, text.length);
    if (end < text.length) {
      const boundary = Math.max(
        text.lastIndexOf('\n', end - 1),
        text.lastIndexOf('. ', end - 1),
        text.lastIndexOf(' ', end - 1),
      );
      if (boundary > start + 700) end = boundary + 1;
    }

    end = safeCut(text, end);
    const chunk = text.slice(start, end).trim();
    if (chunk) chunks.push(chunk);
    if (end >= text.length) break;
    // Advance from the actual boundary, retaining overlap without skipping text.
    start = safeCut(text, end - overlap);
  }

  return chunks;
}
