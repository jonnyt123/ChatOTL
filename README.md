# ChatOTL

ChatOTL is an independent rebuild of the original Lovable project as a standalone TypeScript web app.

## What this rebuild includes

- Next.js app structure
- ChatOTL landing page copy and product positioning
- Private AI chat UI
- OpenAI-compatible server-side AI provider layer
- DeepSeek-ready environment configuration
- Supabase-ready client scaffolding
- No Lovable runtime dependency

## Local setup

```bash
npm install
cp .env.example .env.local
npm run dev
```

## Required environment variables

```bash
DEEPSEEK_API_KEY=
AI_BASE_URL=https://api.deepseek.com
AI_MODEL=deepseek-chat
NEXT_PUBLIC_SUPABASE_URL=
NEXT_PUBLIC_SUPABASE_ANON_KEY=
SUPABASE_SERVICE_ROLE_KEY=
```

## Scripts

```bash
npm run dev
npm run build
npm run start
npm run lint
```

## Notes

The first migration commit is a clean independent baseline. Lovable-specific project files, MCP manifests, generated workspace metadata, and hidden Lovable runtime assumptions are excluded.