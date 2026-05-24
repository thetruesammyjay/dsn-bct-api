# DSN x BCT LLM Agent Challenge — API

A FastAPI backend implementing two agentic pipelines for the DSN x BCT LLM Agent Challenge. Task A (User Modeling) generates persona-conditioned reviews via Retrieval-Augmented Generation and Gemini. Task B (Recommendation) performs two-stage hybrid retrieval and Gemini-powered reranking over a business catalog, with culturally localised Nigerian English output.

---

## Table of Contents

- [Architecture](#architecture)
- [Repository Layout](#repository-layout)
- [Endpoints](#endpoints)
- [Request and Response Schemas](#request-and-response-schemas)
- [Local Setup](#local-setup)
- [Docker](#docker)
- [Environment Variables](#environment-variables)
- [Smoke Tests](#smoke-tests)
- [Data and Notices](#data-and-notices)

---

## Architecture

### System Overview

```mermaid
flowchart TB
  subgraph startup [Container Startup]
    P[STARTUP_PREWARM=all]
    S[shared_models.warm_shared_weights]
    A[UserModelingService.warm — RAG index]
    B[RecommendationService.ensure_catalog]
    P --> S --> A
    P --> B
  end

  subgraph taskA [POST /user-modeling]
    R1[yelp_rag_retrieve]
    G1[gemini_generate]
    P1[parse_stars_review]
    R1 --> G1 --> P1
  end

  subgraph taskB [POST /recommendation]
    E2[embedded_persona_context]
    V2[vector_retrieval_top_K]
    G2[gemini_reason_and_rank]
    E2 --> V2 --> G2
  end

  S -.-> R1
  S -.-> E2
```

### Task A — User Modeling Pipeline

```mermaid
sequenceDiagram
  participant Client
  participant API as app/main.py
  participant UMS as UserModelingService
  participant RAG as TaskAReviewRagIndex
  participant Embedder as SentenceTransformer
  participant Gemini as Gemini API

  Client->>API: POST /user-modeling {persona, product}
  API->>UMS: generate(persona, product)
  UMS->>RAG: retrieve(persona, product, embedder, top_k)
  RAG->>Embedder: encode(persona + product)
  Embedder-->>RAG: query vector
  RAG-->>UMS: top-K Yelp review snippets
  UMS->>Gemini: generate_text(system_instruction, user_text + snippets)
  Gemini-->>UMS: raw Stars + Review text
  UMS->>UMS: parse_model_output(raw)
  Note over UMS: Retry once with fix prompt if parse fails
  UMS-->>API: {stars, review, agent_steps, rag_snippets_used}
  API-->>Client: UserModelingResponse
```

### Task B — Recommendation Pipeline

```mermaid
sequenceDiagram
  participant Client
  participant API as app/main.py
  participant REC as RecommendationService
  participant Catalog as CatalogIndex
  participant Embedder as SentenceTransformer
  participant Gemini as Gemini API

  Client->>API: POST /recommendation {persona, city, state, chat_history}
  API->>REC: recommend(persona, city, state, chat_history, top_k, top_n)
  REC->>REC: build_query_text(persona, last-4 chat turns)
  REC->>Embedder: encode(query_text)
  Embedder-->>REC: query vector
  REC->>Catalog: retrieve(query_emb, top_k, city, state)
  Note over Catalog: Cosine similarity over normalized JSONL embeddings
  Catalog-->>REC: top-K candidate businesses
  REC->>Gemini: chat_rank_gemini(persona, chat_history, candidates, top_n)
  Note over Gemini: Structured JSON output via response_schema
  Gemini-->>REC: ranked recommendations with Nigerian English rationales
  Note over REC: Fallback to retrieval order if Gemini output unparseable
  REC-->>API: {recommendations, candidates_considered, agent_steps}
  API-->>Client: RecommendationResponse
```

### Module Dependency Graph

```mermaid
graph LR
  main["app/main.py<br/>FastAPI routes + lifespan"] --> UMS["app/user_modeling.py<br/>Task A service"]
  main --> REC["app/recommendation_pipeline.py<br/>Task B service"]
  UMS --> RAG["app/task_a_rag.py<br/>RAG index"]
  UMS --> GC["app/gemini_client.py<br/>Gemini API"]
  UMS --> SM["app/shared_models.py<br/>SentenceTransformer cache"]
  REC --> GC
  REC --> SM
  RAG --> SM
```

---

## Repository Layout

| Path | Role |
|------|------|
| `app/main.py` | FastAPI application, routes, and lifespan prewarm |
| `app/user_modeling.py` | Task A: RAG retrieval, Gemini generation, output parsing |
| `app/user_modeling_prompt.py` | Task A: prompt assembly with RAG examples |
| `app/task_a_rag.py` | Task A: JSONL-backed cosine-similarity RAG index |
| `app/recommendation_pipeline.py` | Task B: catalog retrieval and Gemini hybrid reranker |
| `app/gemini_client.py` | Thread-safe Gemini API client (single/chat generate) |
| `app/shared_models.py` | Shared SentenceTransformer cache and prewarm logic |
| `app/_paths.py` | Submission root path resolver |
| `scripts/build_task_a_review_rag.py` | Yelp reviews + businesses to Task A embedded JSONL |
| `scripts/build_business_catalog.py` | Yelp `business.json` to catalog JSONL |
| `scripts/embed_catalog.py` | Embed catalog JSONL with local SentenceTransformer |
| `scripts/docker_build_assets.py` | Docker build: HF model prefetch + index creation |
| `env.example` | Copy to `.env` before running locally |
| `AGENT_WORKFLOW.md` | Step-by-step agent narrative with architecture tables |
| `NOTICES.txt` | Data and third-party service disclosures |

---

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Service info and route index |
| GET | `/health` | Health check |
| POST | `/user-modeling` | Task A: generate star rating and review |
| POST | `/task-1` | Alias for `/user-modeling` |
| POST | `/recommendation` | Task B: rank business recommendations |
| POST | `/task-2` | Alias for `/recommendation` |

Interactive API docs are available at `/docs` once the server is running.

---

## Request and Response Schemas

### Task A — User Modeling

**Request**

```json
{
  "persona": "user_id: stub_user_0\ndisplay_name: Jordan\nyelping_since: 2018-06-01\nreviews_written: 42\naverage_stars_across_reviews: 3.9\nuseful_votes_given: 12\nfunny_votes_given: 2\ncool_votes_given: 4\nfans: 1\nelite_years: none\nfriend_count: 28",
  "product": "name: Riverfront Ramen\ncategories: Restaurants, Japanese, Ramen\nlocation: Portland, OR\nbusiness_avg_stars: 4.1\nbusiness_review_count: 256\nis_open: 1",
  "include_raw": false
}
```

**Response**

```json
{
  "task": "1_user_modeling",
  "agent_steps": ["yelp_rag_retrieve", "gemini_generate", "parse_stars_review"],
  "rag_snippets_used": 5,
  "stars": 4,
  "review": "...",
  "parse_ok": true,
  "raw": null
}
```

If the RAG index is not present, `yelp_rag_retrieve` is omitted from `agent_steps` and `rag_snippets_used` is `0`.

### Task B — Recommendation

**Request**

```json
{
  "persona": "display_name: Morgan\nreviews_written: 120\naverage_stars_across_reviews: 4.1\nelite_years: none",
  "city": null,
  "state": null,
  "chat_history": [],
  "top_k_retrieval": 40,
  "top_n_final": 10
}
```

**Response**

```json
{
  "task": "2_recommendation",
  "agent_steps": ["embedding_retrieval", "llm_rerank_hybrid"],
  "candidates_considered": 40,
  "recommendations": [
    {
      "business_id": "...",
      "rank": 1,
      "rationale": "..."
    }
  ]
}
```

---

## Local Setup

### Prerequisites

- Python 3.10 or later
- A Gemini API key (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)
- Yelp Academic Dataset files (`review.json`, `business.json`) if building RAG and catalog indexes

### Install dependencies

```bash
cp env.example .env
# Edit .env and set GEMINI_API_KEY
pip install -r requirements.txt
```

### Build the Task A review RAG index

Requires Yelp `review.json` and `business.json`:

```bash
python scripts/build_task_a_review_rag.py \
  --review-json path/to/yelp_academic_dataset_review.json \
  --business-json path/to/yelp_academic_dataset_business.json \
  --output data/task_a_reviews_embedded.jsonl \
  --max-rows 12000
```

The index is optional — Task A generation runs without it (no RAG snippets).

### Build the Task B business catalog

```bash
python scripts/build_business_catalog.py --max-rows 30000 --only-open
python scripts/embed_catalog.py --batch-size 64
```

Use the same `LOCAL_EMBEDDING_MODEL` value (default `all-MiniLM-L6-v2`) for both index build and runtime. A mismatch between build-time and runtime embedding models will produce incorrect retrieval results.

### Start the API server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080
# or
PORT=8080 python -m app.main
```

---

## Docker

### Build

```bash
docker build -t dsn-llm-agent-challenge \
  --build-arg HF_TOKEN="$HF_TOKEN" \
  --build-arg HUGGING_FACE_HUB_TOKEN="$HUGGING_FACE_HUB_TOKEN" .
```

`HF_TOKEN` is optional and is only needed during `docker build` to avoid Hub rate limits when downloading public models. It is not needed at container runtime.

### Run

```bash
docker run --env-file .env -p 7860:7860 dsn-llm-agent-challenge
```

### Docker Compose

```bash
docker compose up --build -d
```

The compose file maps port `7860` by default. Override with `HOST_PORT`:

```bash
HOST_PORT=8080 docker compose up --build -d
```

### Build vs runtime behaviour

| Phase | What runs | Result |
|-------|-----------|--------|
| `docker build` | `scripts/docker_build_assets.py` — downloads embedding model snapshot, builds catalog and RAG JSONL (stubs if Yelp data absent) | Model files and indexes baked into the image |
| Container start | `STARTUP_PREWARM=all` — loads shared embedder, Task A RAG index, Task B catalog | One-time warm load; subsequent requests are fast |
| Each request | `asyncio.to_thread` + shared embeddings + Gemini API | No per-request model load |

The image sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` so the running container does not call the Hugging Face Hub after build.

To use pre-built local indexes instead of the baked stubs, bind-mount the data directory:

```yaml
volumes:
  - ./data:/code/data
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | — | Required for Gemini generation. |
| `GENERATION_BACKEND` | `auto` | `gemini`, `local`, or `auto` (picks Gemini when an API key is set). |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model identifier. |
| `SKIP_LOCAL_LLM_HUB_DOWNLOAD` | `1` | Set to `1` during Docker build to skip local Qwen download. |
| `LOCAL_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer model used for both Task A RAG and Task B retrieval. |
| `TASK_A_REVIEWS_EMBEDDED` | `data/task_a_reviews_embedded.jsonl` | Path to Task A RAG snippet JSONL. |
| `TASK_A_RAG_TOP_K` | `5` | Number of review snippets retrieved for Task A style calibration. |
| `TASK_A_MAX_TOKENS` | `1024` | Token budget for Task A Gemini generation. |
| `TASK_A_TEMPERATURE` | `0.35` | Sampling temperature for Task A. |
| `TASK_B_EMBEDDED_CATALOG` | `data/business_catalog_embedded.jsonl` | Path to embedded business catalog JSONL. |
| `TASK_B_MAX_OUTPUT_TOKENS` | `256` | Max tokens for Task B Gemini reranker output. |
| `STARTUP_PREWARM` | `all` | Warm shared embedder and indexes at startup. Set to `none` to disable. |
| `SKIP_STARTUP_PREWARM` | — | Set to `1` to skip all startup prewarming. |
| `HF_TOKEN` | — | Optional Hugging Face token for Docker build-time model downloads only. |

> The active code paths for both Task A and Task B require `GENERATION_BACKEND=gemini` (or `auto` with a valid API key). Local causal LLM inference via Qwen is not used by the current runtime.

---

## Smoke Tests

Once the server is running (Docker default port `7860`, local uvicorn default `8080`):

```bash
# Health check
curl http://localhost:8080/health

# Task A
curl -X POST http://localhost:8080/user-modeling \
  -H "Content-Type: application/json" \
  -d '{"persona": "display_name: Jordan\nreviews_written: 42", "product": "name: Ramen House\ncategories: Restaurants"}'

# Task B
curl -X POST http://localhost:8080/recommendation \
  -H "Content-Type: application/json" \
  -d '{"persona": "display_name: Morgan\nreviews_written: 120", "top_k_retrieval": 15, "top_n_final": 5}'
```

Interactive OpenAPI docs: `http://localhost:8080/docs`

---

## Reproducibility Checklist

1. Copy `env.example` to `.env` and set `GEMINI_API_KEY`.
2. Build indexes if needed:
   ```bash
   python scripts/build_task_a_review_rag.py
   python scripts/build_business_catalog.py
   python scripts/embed_catalog.py
   ```
3. Start the server:
   ```bash
   docker compose up
   # or
   uvicorn app.main:app --host 0.0.0.0 --port 8080
   ```
4. Confirm startup log output: `Startup prewarm complete.`
5. Run smoke tests against `/health`, `/user-modeling`, and `/recommendation`.

---

## Data and Notices

See [`NOTICES.txt`](NOTICES.txt) for third-party data and service disclosures.

The Yelp Academic Dataset is subject to Yelp's Dataset Agreement. Do not commit raw Yelp JSON files (`review.json`, `business.json`) or the `.env` file to version control.

---

## License

MIT
