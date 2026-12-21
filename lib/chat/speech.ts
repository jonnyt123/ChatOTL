const retainedUtterances = new Set<SpeechSynthesisUtterance>();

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

export function unlockSpeechSynthesis(): boolean {
  if (typeof window === 'undefined' || !('speechSynthesis' in window) ||
      typeof SpeechSynthesisUtterance === 'undefined') return false;

  // iOS Safari requires the first speech request to originate from a user gesture.
  // A silent primer unlocks later automatic replies for this page session.
  const primer = new SpeechSynthesisUtterance('');
  primer.volume = 0;
  primer.rate = 10;
  retainUtterance(primer);
  window.speechSynthesis.speak(primer);
  return true;
}

export function speakReply(content: string): boolean {
  if (typeof window === 'undefined' || !('speechSynthesis' in window) ||
      typeof SpeechSynthesisUtterance === 'undefined') return false;

  const text = speechTextFromReply(content);
  if (!text) return false;

  // Queue instead of cancel-then-speak: Safari can discard a new utterance
  // when cancel() is called immediately before speak().
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = navigator.language || 'en-US';
  retainUtterance(utterance);
  window.speechSynthesis.speak(utterance);
  return true;
}

export function cancelSpeech(): void {
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }
  retainedUtterances.clear();
}
