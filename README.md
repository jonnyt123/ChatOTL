# ChatOTL

ChatOTL is an independently built AI workspace for conversations, files and projects. It includes its own application, workspace features, orchestration and AI infrastructure, alongside third-party model integrations. ChatOTL also develops and trains its own experimental language model, OTL Nano, and associated neural architectures and inference systems.

DeepSeek remains the production default. OTL Nano53 is selectable as an opt-in experimental preview in chat, with an explicit reliability warning; until an independently approved, cryptographically signed corpus approval, trained checkpoint and private inference service are available, preview requests fail closed without consuming a message credit or falling back to DeepSeek. See [Nano53 preview status](docs/NANO53_PREVIEW.md), [technology and research](https://www.chatotl.com/research), [methodology](docs/model-research.md), [model cards](docs/model-cards.md) and the [research source](https://github.com/jonnyt123/ChatOTL/tree/research/otl-models/research/otl-ai) for technical evidence.

[Use ChatOTL](https://www.chatotl.com)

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
