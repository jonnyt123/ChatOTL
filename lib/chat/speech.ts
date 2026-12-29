const retainedUtterances = new Set<SpeechSynthesisUtterance>();
let speechGeneration = 0;
const MAX_SPEECH_CHUNK_LENGTH = 1800;

function retainUtterance(utterance: SpeechSynthesisUtterance) {
  retainedUtterances.add(utterance);
  const release = () => retainedUtterances.delete(utterance);
  utterance.addEventListener('end', release, { once: true });
  utterance.addEventListener('error', release, { once: true });
}

export function speechTextFromReply(content: string): string {
  return content
    .replace(/\x60\x60\x60[\s\S]*?(?:\x60\x60\x60|$)/g, ' ')
    .replace(/~~~[\s\S]*?(?:~~~|$)/g, ' ')
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]+)\]\((?:[^()]|\([^()]*\))*\)/g, '$1')
    .replace(/^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$/gm, ' ')
    .replace(/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/gm, ' ')
    .replace(/^\s{0,3}#{1,6}\s+/gm, '')
    .replace(/^\s{0,3}>\s?/gm, '')
    .replace(/^\s*(?:[-*+]|\d+[.)])\s+/gm, '')
    .replace(/[*_~\x60]/g, '')
    .replace(/^\s*\|\s*/gm, '')
    .replace(/\s*\|\s*$/gm, '')
    .replace(/\|/g, ', ')
    .replace(/https?:\/\/\S+/g, '')
    .replace(/<[^>]*>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function splitSpeechText(text: string, maxChunkLength = MAX_SPEECH_CHUNK_LENGTH): string[] {
  const normalized = text.replace(/\s+/g, ' ').trim();
  if (!normalized) return [];
  if (!Number.isInteger(maxChunkLength) || maxChunkLength < 2) {
    throw new RangeError('Speech chunk length must be an integer of at least 2 characters.');
  }

  const chunks: string[] = [];
  let remaining = normalized;

  while (remaining.length > maxChunkLength) {
    const minimumBoundary = Math.floor(maxChunkLength * 0.6);
    let boundary = -1;

    // Prefer ending a chunk at sentence punctuation, but avoid very short chunks.
    for (let index = maxChunkLength; index >= minimumBoundary; index -= 1) {
      if (/[.!?;:]/.test(remaining[index - 1] ?? '') && /\s/.test(remaining[index] ?? '')) {
        boundary = index;
        break;
      }
    }

    // Otherwise split at a word boundary; only split a long unbroken token as a last resort.
    if (boundary < 0) {
      const whitespace = remaining.lastIndexOf(' ', maxChunkLength);
      boundary = whitespace >= minimumBoundary ? whitespace : maxChunkLength;
    }

    // Never separate the two UTF-16 code units that represent a supplementary character.
    const previousCodeUnit = remaining.charCodeAt(boundary - 1);
    const nextCodeUnit = remaining.charCodeAt(boundary);
    if (previousCodeUnit >= 0xd800 && previousCodeUnit <= 0xdbff &&
        nextCodeUnit >= 0xdc00 && nextCodeUnit <= 0xdfff) {
      boundary -= 1;
    }

    chunks.push(remaining.slice(0, boundary).trim());
    remaining = remaining.slice(boundary).trimStart();
  }

  if (remaining) chunks.push(remaining);
  return chunks;
}

export function unlockSpeechSynthesis(): boolean {
  if (typeof window === 'undefined' || !('speechSynthesis' in window) ||
      typeof SpeechSynthesisUtterance === 'undefined') return false;

  // iOS Safari requires the first speech request to originate from a user gesture.
  // A silent primer unlocks later automatic replies for this page session.
  let primer: SpeechSynthesisUtterance | null = null;
  try {
    primer = new SpeechSynthesisUtterance('');
    primer.volume = 0;
    primer.rate = 10;
    retainUtterance(primer);
    window.speechSynthesis.speak(primer);
    return true;
  } catch {
    if (primer) retainedUtterances.delete(primer);
    return false;
  }
}

export function speakReply(content: string, onComplete?: (failed?: boolean) => void): boolean {
  if (typeof window === 'undefined' || !('speechSynthesis' in window) ||
      typeof SpeechSynthesisUtterance === 'undefined') return false;

  const text = speechTextFromReply(content);
  if (!text) return false;

  const language = typeof navigator !== 'undefined' && navigator.language ? navigator.language : 'en-US';
  const chunks = splitSpeechText(text);
  const generation = ++speechGeneration;
  let index = 0;

  const playNext = (): boolean => {
    if (generation !== speechGeneration) return false;
    if (index >= chunks.length) {
      onComplete?.();
      return false;
    }
    let utterance: SpeechSynthesisUtterance | null = null;
    try {
      utterance = new SpeechSynthesisUtterance(chunks[index++]);
      utterance.lang = language;
      retainUtterance(utterance);
      utterance.addEventListener('end', () => {
        if (generation === speechGeneration) playNext();
      }, { once: true });
      utterance.addEventListener('error', () => {
        if (generation === speechGeneration) {
          speechGeneration += 1;
          onComplete?.(true);
        }
      }, { once: true });
      window.speechSynthesis.speak(utterance);
      return true;
    } catch {
      if (utterance) retainedUtterances.delete(utterance);
      // Speech is optional: playback failures must not fail the chat reply.
      onComplete?.(true);
      return false;
    }
  };

  return playNext();
}

export function cancelSpeech(): void {
  speechGeneration += 1;
  try {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  } catch {
    // Still release retained utterances when a WebView speech service is unavailable.
  } finally {
    retainedUtterances.clear();
  }
}
