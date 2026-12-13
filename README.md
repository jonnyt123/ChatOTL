# ChatOTL

**Independent AI workspace. Independently developed language models.**

[Use ChatOTL](https://www.chatotl.com) · [Model research](https://www.chatotl.com/research) · [Research source](https://github.com/jonnyt123/ChatOTL/tree/research/otl-models/research/otl-ai) · [Model cards](docs/model-cards.md)

ChatOTL is an independently built AI workspace for conversations, files and projects. Alongside the live product, ChatOTL develops and trains its own experimental language models, neural architectures and inference systems.

**Production disclosure:** live chat currently uses DeepSeek through a server-side provider layer. ChatOTL’s independently trained models are research checkpoints, not models available to production chat users.

## Independent model research

Verified snapshot: December 13, 2026. Foundation47 recovered 36,000 causal updates and 27,647,814 target exposures across wide and twelve-layer FF1536. The research corpus contains 2,715,514 documents and 1,396,737,385 extended-tokenizer tokens (not unique training exposures).

| Experimental architecture | Selected step | Fixed unseen perplexity | Evidence |
| --- | ---: | ---: | --- |
| Wide (8 layers, FF768) | 468640 | 2.965480 | [Weights and benchmark](https://github.com/jonnyt123/ChatOTL/tree/705ce7e8fcde5ce976bb439fb9c2f3ff271b2e33/research/otl-ai/foundation44/wide-output) |
| Deep12 (FF768) | 336640 | 3.000311 | [Weights and benchmark](https://github.com/jonnyt123/ChatOTL/tree/7c7af757cd9bd3fbfbcf51bce2e7a60613be87ac/research/otl-ai/foundation45/deep-output) |
| Deep FF1536 | 294640 | 3.028031 | [Weights and benchmark](https://github.com/jonnyt123/ChatOTL/tree/5b27dda63a0b1702cbdf795af82d8428a5440144/research/otl-ai/foundation44/scale-output) |
| Wide FF1536 | 456640 | 2.983162 | [Migration and benchmark](https://github.com/jonnyt123/ChatOTL/tree/0261034a7d67356b93c5a902d6c585b3925f95c1/research/otl-ai/foundation46/capacity-output) |

Lower perplexity is better on this fixed TinyStories panel, not evidence of general intelligence or production readiness. The expanded eight-layer candidate regressed relative to its parent and is not promoted. Numerical native INT8 tests and extraction routing are constrained research experiments, not general reasoning qualification. Read the [methodology and limitations](docs/model-research.md).

## Live product

- Next.js / TypeScript web app with AI chat, file-grounded conversations, Context Fusion and project workspaces.
- DeepSeek-backed chat, Supabase authentication and storage, and Stripe subscriptions.
- Separate research branch and immutable model checkpoints; no experimental inference in production.

## Local setup

```bash
npm ci
cp .env.example .env.local
npm run dev
```

Configure the required environment variables in your local environment (never commit secrets):

```bash
DEEPSEEK_API_KEY=
AI_BASE_URL=https://api.deepseek.com
AI_MODEL=deepseek-chat
NEXT_PUBLIC_SUPABASE_URL=
NEXT_PUBLIC_SUPABASE_ANON_KEY=
SUPABASE_SERVICE_ROLE_KEY=
```

See `.env.example` for the current configuration options.

## Verification

```bash
npm run typecheck
npm test
npm run lint
npm run build
```

Production releases require existing CI and browser checks. Research models remain isolated until separately qualified.
