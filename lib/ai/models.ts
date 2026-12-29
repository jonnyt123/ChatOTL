export const DEEPSEEK_CHAT_MODEL = 'deepseek-chat';
export const DEEPSEEK_REASONER_MODEL = 'deepseek-reasoner';
export const OTL_NANO53_PREVIEW_MODEL = 'otl-nano53-preview';

export const CHAT_MODEL_OPTIONS = [
  { value: DEEPSEEK_CHAT_MODEL, label: 'DeepSeek Chat' },
  { value: DEEPSEEK_REASONER_MODEL, label: 'DeepSeek Reasoner' },
  { value: OTL_NANO53_PREVIEW_MODEL, label: 'OTL Nano53 · Experimental' },
] as const;

export const OTL_NANO53_PREVIEW_WARNING =
  'OTL Nano53 is still under active development and has not passed release qualification. Responses may be incomplete, incorrect, or nonsensical. Do not rely on them for important decisions. Nano53 never silently falls back to DeepSeek.';

export function isChatModel(value: string): boolean {
  return CHAT_MODEL_OPTIONS.some((option) => option.value === value);
}

export function chatModelLabel(value: string): string {
  return CHAT_MODEL_OPTIONS.find((option) => option.value === value)?.label ?? value;
}
