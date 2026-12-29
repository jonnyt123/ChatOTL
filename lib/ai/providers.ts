const MAX_SSE_FRAME_CHARS = 256_000;

export type ChatRole = 'system' | 'user' | 'assistant';

export type ChatMessage = {
  role: ChatRole;
  content: string;
};

export type ChatCompletionRequest = {
  messages: ChatMessage[];
  model?: string;
  temperature?: number;
  signal?: AbortSignal;
};

export type AIProvider = {
  id: string;
  createChatCompletion(input: ChatCompletionRequest): Promise<string>;
  streamChatCompletion(input: ChatCompletionRequest): AsyncGenerator<string>;
};

type ProviderOptions = {
  apiKey: string;
  baseUrl: string;
  defaultModel: string;
};

export class OpenAICompatibleProvider implements AIProvider {
  id = 'openai-compatible';

  private readonly options: ProviderOptions;

  constructor(options: ProviderOptions) {
    this.options = options;
  }

  async *streamChatCompletion(input: ChatCompletionRequest): AsyncGenerator<string> {
    const response = await this.request(input, true);

    if (!response.body) throw new Error('AI provider returned no response stream.');

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = '';
    let finished = false;
    try {
      while (true) {
        const { value, done } = await reader.read();
        pending += decoder.decode(value, { stream: !done });
        const lines = pending.split(/\r?\n/);
        pending = done ? '' : (lines.pop() ?? '');
        for (const line of lines) {
          if (line.length > MAX_SSE_FRAME_CHARS) {
            throw new Error('AI provider stream frame exceeded the size limit.');
          }
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (!data) continue;
          if (data === '[DONE]') return;
          let frame: { error?: unknown; choices?: Array<{ delta?: { content?: unknown }; finish_reason?: unknown }> } | null;
          try {
            frame = JSON.parse(data);
          } catch {
            throw new Error('AI provider returned an invalid stream frame.');
          }
          if (frame?.error) throw new Error('AI provider reported a streaming error.');
          const choice = frame?.choices?.[0];
          const finishReason = choice?.finish_reason;
          if (typeof finishReason === 'string' && finishReason !== 'stop') {
            throw new Error('AI provider ended the reply before it was complete.');
          }
          if (finishReason === 'stop') finished = true;
          const token = choice?.delta?.content;
          if (typeof token === 'string' && token) yield token;
        }
        if (done) {
          if (!finished) throw new Error('AI provider stream ended before confirming completion.');
          return;
        }
        if (pending.length > MAX_SSE_FRAME_CHARS) {
          throw new Error('AI provider stream frame exceeded the size limit.');
        }
      }
    } finally {
      await reader.cancel().catch(() => undefined);
      reader.releaseLock();
    }
  }

  private async request(input: ChatCompletionRequest, stream: boolean): Promise<Response> {
    const timeout = AbortSignal.timeout(stream ? 90_000 : 60_000);
    const response = await fetch(`${this.options.baseUrl.replace(/\/$/, '')}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${this.options.apiKey}`,
      },
      // Do not forward prompts through an unexpected redirect target.
      redirect: 'error',
      signal: input.signal ? AbortSignal.any([input.signal, timeout]) : timeout,
      body: JSON.stringify({
        model: input.model ?? this.options.defaultModel,
        messages: input.messages,
        temperature: input.temperature ?? 0.7,
        ...(stream ? { stream: true } : {}),
      }),
    });

    if (!response.ok) {
      await response.body?.cancel().catch(() => undefined);
      throw new Error(`AI provider request failed (HTTP ${response.status}).`);
    }
    return response;
  }

  async createChatCompletion(input: ChatCompletionRequest): Promise<string> {
    const response = await this.request(input, false);
    const data = await response.json();
    const content = data?.choices?.[0]?.message?.content;

    if (typeof content !== 'string' || !content.trim()) {
      throw new Error('AI provider returned an invalid response shape.');
    }

    return content;
  }
}

export function getNano53PreviewProvider(): AIProvider | null {
  const apiKey = process.env.OTL_NANO53_API_KEY?.trim();
  const baseUrl = process.env.OTL_NANO53_API_BASE_URL?.trim();
  if (!apiKey || !baseUrl) return null;

  let endpoint: URL;
  try {
    endpoint = new URL(baseUrl);
  } catch {
    return null;
  }
  const localDevelopmentHost = ['localhost', '127.0.0.1', '[::1]'].includes(endpoint.hostname);
  if (endpoint.protocol !== 'https:' &&
      !(process.env.NODE_ENV !== 'production' && endpoint.protocol === 'http:' && localDevelopmentHost)) {
    return null;
  }
  if (endpoint.username || endpoint.password || endpoint.search || endpoint.hash) return null;

  return new OpenAICompatibleProvider({
    apiKey,
    baseUrl: endpoint.toString().replace(/\/$/, ''),
    defaultModel: 'otl-nano53-preview',
  });
}

export function getDefaultProvider(): AIProvider {
  const apiKey = process.env.DEEPSEEK_API_KEY?.trim();

  if (!apiKey) {
    throw new Error('Missing DEEPSEEK_API_KEY.');
  }

  return new OpenAICompatibleProvider({
    apiKey,
    baseUrl: process.env.AI_BASE_URL ?? 'https://api.deepseek.com',
    defaultModel: process.env.AI_MODEL ?? 'deepseek-chat',
  });
}
