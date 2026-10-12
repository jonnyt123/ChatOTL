export type ChatRole = 'system' | 'user' | 'assistant';

export type ChatMessage = {
  role: ChatRole;
  content: string;
};

export type ChatCompletionRequest = {
  messages: ChatMessage[];
  model?: string;
  temperature?: number;
};

export type AIProvider = {
  id: string;
  createChatCompletion(input: ChatCompletionRequest): Promise<string>;
};

export class OpenAICompatibleProvider implements AIProvider {
  id = 'openai-compatible';

  constructor(
    private readonly options: {
      apiKey: string;
      baseUrl: string;
      defaultModel: string;
    },
  ) {}

  async createChatCompletion(input: ChatCompletionRequest): Promise<string> {
    const response = await fetch(`${this.options.baseUrl.replace(/\/$/, '')}/v1/chat/completions`, {
      method: 'POST',
      signal: AbortSignal.timeout(60_000),
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${this.options.apiKey}`,
      },
      body: JSON.stringify({
        model: input.model ?? this.options.defaultModel,
        messages: input.messages,
        temperature: input.temperature ?? 0.7,
      }),
    });

    if (!response.ok) {
      const detail = await response.text();
      throw new Error(`AI provider failed: ${response.status} ${detail}`);
    }

    const data = await response.json();
    const content = data?.choices?.[0]?.message?.content;

    if (typeof content !== 'string') {
      throw new Error('AI provider returned an invalid response shape.');
    }

    return content;
  }
}

export function getDefaultProvider(): AIProvider {
  const apiKey = process.env.DEEPSEEK_API_KEY;

  if (!apiKey) {
    throw new Error('Missing DEEPSEEK_API_KEY.');
  }

  return new OpenAICompatibleProvider({
    apiKey,
    baseUrl: process.env.AI_BASE_URL ?? 'https://api.deepseek.com',
    defaultModel: process.env.AI_MODEL ?? 'deepseek-chat',
  });
}
