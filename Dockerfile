# RepoLens public demo: ONE container that serves the website and the API.
# Lite mode (keyword + call graph search, cloud LLM) so it fits a 512 MB free instance.
#
#   docker build -t repolens .
#   docker run -p 10000:10000 -e REPOLENS_LLM_API_KEY=... -e REPOLENS_LLM_MODEL=... repolens

# ---- stage 1: build the website into plain HTML/JS files ----
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
# NEXT_PUBLIC_API_URL is empty on purpose: the page calls /api/... on whatever server it came from
ENV NEXT_TELEMETRY_DISABLED=1 REPOLENS_STATIC_EXPORT=1 NEXT_PUBLIC_API_URL=""
RUN npm run build

# ---- stage 2: the Python server ----
FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements-lite.txt ./
RUN pip install --no-cache-dir -r requirements-lite.txt

COPY repolens/ ./repolens/
COPY deploy/ ./deploy/
COPY --from=web /web/out ./web-out

# demo defaults. the LLM key and model are NOT here: set them on the host (see DEPLOY.md)
ENV REPOLENS_DATA_DIR=/app/data \
    REPOLENS_EMBED_MODEL=none \
    REPOLENS_RERANK_MODEL=none \
    REPOLENS_WEB_DIR=/app/web-out \
    REPOLENS_LLM_PROVIDER=openai \
    REPOLENS_RATE_LIMIT=on \
    REPOLENS_ALLOW_ADD=off \
    REPOLENS_AGENT_MAX_STEPS=4 \
    REPOLENS_AGENT_TOOL_RESULT_CHARS=2000 \
    REPOLENS_PROMPT_MAX_CHARS=12000 \
    PYTHONUNBUFFERED=1

# index the demo repos NOW so they are part of the image
# (lite indexing needs no ML model: a few seconds per repo)
RUN grep -v '^#' deploy/starter_repos.txt | grep -v '^$' | while read -r repo; do \
        python -m repolens index "$repo" || exit 1; \
    done

EXPOSE 10000
# hosts like Render tell us the port through $PORT
CMD ["sh", "-c", "python -m repolens serve --host 0.0.0.0 --port ${PORT:-10000}"]
