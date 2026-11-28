# Deploying RepoLens

This puts a public demo online at zero cost: one Docker container that serves both the website and the API.

## What gets deployed

The public demo runs in **lite mode**: keyword (BM25) + call graph search, with no ML model on the server.

| | Local | Public demo (lite) |
| --- | --- | --- |
| Search | BM25 + call graph by default; embeddings + reranker available with `--mode graph` | BM25 + call graph |
| ML models on the server | optional (about 1.5 GB of RAM with PyTorch) | none |
| Memory | 2 GB+ if the models are loaded | about 130 MB with 7 repos loaded |
| LLM | Ollama on your machine | free cloud API (Groq, Gemini, ...) |
| Repos | any, added from the UI | a fixed list, indexed when the image is built |

Lite mode is not a downgrade in search quality: on the 140-question benchmark, BM25 + call graph scored higher than the full neural pipeline (Recall@8 87% vs 84%, see the README), which is why it is also the local default. What the demo gives up is indexing new repos from the UI. It skips the models because free hosts give about 512 MB of RAM and PyTorch alone doesn't fit.

Why a fixed repo list: free hosts wipe the disk on every restart. The index is built into the image (`deploy/starter_repos.txt`), so it survives restarts. Edit that file to change which repos the demo offers.

## Steps (Render, free plan)

1. **Get a free LLM API key.** Any OpenAI-compatible provider works. Two with free tiers:
   - Groq: create a key at console.groq.com. Base URL `https://api.groq.com/openai/v1`.
   - Google Gemini: create a key at aistudio.google.com. Base URL `https://generativelanguage.googleapis.com/v1beta/openai`.

   Copy a model name from the provider's own model list (names change often). Check your rate limits on the provider's limits page: the free tiers count tokens per minute, and that number decides how many questions per minute the demo can answer.

2. **Push this repo to GitHub** (the `Dockerfile` and `render.yaml` must be on `main`).

3. **Create the service.** In the Render dashboard: New, then Blueprint, then pick this repo. Render reads `render.yaml` and asks for two values:
   - `REPOLENS_LLM_API_KEY`: the key from step 1
   - `REPOLENS_LLM_MODEL`: the model name from step 1

   If you chose Gemini, also change `REPOLENS_LLM_BASE_URL` in the service's Environment tab.

4. **Wait for the build** (several minutes: it builds the website, installs Python packages, and indexes the demo repos). When it's live, open the `.onrender.com` URL.

Things to know about the free plan:

- The service sleeps after 15 minutes without traffic. The next visit takes about a minute to wake it up. The page shows a message while it waits.
- Every push to `main` rebuilds and redeploys.

## Settings

Set these as environment variables on the host. The Dockerfile already sets sensible demo defaults.

| Variable | Demo default | Meaning |
| --- | --- | --- |
| `REPOLENS_LLM_API_KEY` | (you set it) | cloud LLM key. Never commit it. |
| `REPOLENS_LLM_MODEL` | (you set it) | model name at the provider |
| `REPOLENS_LLM_BASE_URL` | Groq | any OpenAI-compatible endpoint |
| `REPOLENS_RATE_LIMIT` | `on` | per-visitor and daily limits |
| `REPOLENS_ASK_PER_MINUTE` / `REPOLENS_ASK_PER_DAY` | 6 / 60 | questions per visitor |
| `REPOLENS_LLM_CALLS_PER_DAY` | 700 | shared daily budget. Keep it under your provider's daily request quota. |
| `REPOLENS_TRUST_PROXY` | `on` (in render.yaml) | read the visitor IP from `X-Forwarded-For`. Only correct behind a proxy. |
| `REPOLENS_ALLOW_ADD` | `off` | let visitors index new repos |
| `REPOLENS_ALLOW_AGENT` | `on` | agent mode. An agent run makes several LLM calls; turn it off if you hit rate limits. |
| `REPOLENS_AGENT_MAX_STEPS` | 4 | tool-calling rounds per agent run |

## Run the same container locally

```bash
docker build -t repolens .
docker run -p 10000:10000 \
  -e REPOLENS_LLM_API_KEY=your-key \
  -e REPOLENS_LLM_MODEL=your-model \
  repolens
# open http://localhost:10000
```

## Troubleshooting

- **Answers say the model isn't set up**: `REPOLENS_LLM_API_KEY` or `REPOLENS_LLM_MODEL` is missing on the host. Search still works without them.
- **"The free model is at its rate limit"**: the provider's per-minute token quota ran out. Wait a minute, lower `REPOLENS_PROMPT_MAX_CHARS`, or turn off agent mode.
- **"rejected the API key"**: the key is wrong, or it belongs to a different provider than `REPOLENS_LLM_BASE_URL`.
- **Build fails while indexing**: a repo in `deploy/starter_repos.txt` was renamed or made private. Remove that line.

## Full-quality hosting

To deploy the full pipeline (embeddings + reranker) you need a host with at least 2 GB of RAM. Use `requirements.txt` instead of `requirements-lite.txt`, drop `REPOLENS_EMBED_MODEL=none` and `REPOLENS_RERANK_MODEL=none`, and expect the image build to download the two models. No free host currently offers that much memory without a card on file.
