# Agent workflow (Task A & Task B)

This document matches the current API `agent_steps`, application implementation, and environment variables. Use it as the backbone for architecture notes, evaluation, and deployment.

## Architecture overview

```mermaid
flowchart TB
  subgraph startup [Container startup]
    P[STARTUP_PREWARM=all]
    S[shared_models.warm_shared_weights]
    A[UserModelingService.warm - RAG index]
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

  S -.-> E2
  S -.-> R1
```

| Layer | Role |
|--------|------|
| **`app/gemini_client.py`** | Gemini API generation for Task A and Task B. |
| **`app/shared_models.py`** | Shared **SentenceTransformer** embedder for RAG and retrieval. |
| **`app/main.py`** | FastAPI routes and lifecycle with `asyncio.to_thread`. |
| **`app/user_modeling.py`** | Task A user simulation: RAG + Gemini generation + output parsing. |
| **`app/recommendation_pipeline.py`** | Task B recommendation: persona retrieval + Gemini reranking. |
| **`scripts/docker_build_assets.py`** | Builds embedding snapshots and JSONL indexes; honors `SKIP_LOCAL_LLM_HUB_DOWNLOAD` for Gemini-first deploys. |

---

## Shared configuration (`.env`)

| Variable | Purpose |
|----------|---------|
| `GENERATION_BACKEND` | `gemini` or `auto` (auto picks Gemini when `GEMINI_API_KEY` / `GOOGLE_API_KEY` is set). |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Required for Gemini API generation. |
| `GEMINI_MODEL` | Model id (default `gemini-2.0-flash`). |
| `SKIP_LOCAL_LLM_HUB_DOWNLOAD` | `1` at Docker build: skip local Qwen download and keep the image Gemini-focused. |
| `LOCAL_EMBEDDING_MODEL` | Shared embedder (default `all-MiniLM-L6-v2`) for Task A RAG and Task B retrieval. |
| `TASK_A_REVIEWS_EMBEDDED` | Path to Task A RAG snippet JSONL. |
| `TASK_A_RAG_TOP_K` | Number of snippets retrieved for Task A (default `5`). |
| `TASK_A_MAX_TOKENS` | Token limit for Task A generation. |
| `TASK_A_TEMPERATURE` | Temperature for Task A Gemini generation. |
| `TASK_B_EMBEDDED_CATALOG` | Path to embedded business catalog JSONL. |
| `TASK_B_MAX_OUTPUT_TOKENS` | Max tokens for Task B Gemini rank output. |
| `STARTUP_PREWARM` | `all` (default): warm shared embedder and indexes at startup. |
| `SKIP_STARTUP_PREWARM` | Set to `1` to skip startup prewarm. |
| `HF_TOKEN` | Optional token for Docker build-time Hub downloads. |

> Note: current app code is Gemini-first. Local causal LLM inference is not used by the active Task A/B code paths.

---

## Shared behaviour

- **Generation:** Gemini API only in active Task A/B code paths.
- **Embeddings:** Local SentenceTransformer embeddings are used for Task A RAG and Task B retrieval.
- **Nigerian English:** Prompt design enforces natural Nigerian English in Task A reviews and Task B rationales.
- **Task A POV:** Reviews must be first-person from the user’s perspective (`I`, `my`, `me`).
- **Failure handling:** Task A retries once with a stricter format/POV fix prompt if parsing fails. Task B falls back to retrieval order with safe rationale text if Gemini output cannot be parsed.
- **Startup preload:** `STARTUP_PREWARM=all` warms the shared embedder and loads indexes before traffic.

---

## Task A — User modeling

**Endpoint:** `POST /user-modeling` (aliases `/task-1`, `/task_a`)

**Input:** `persona`, `product`, `include_raw`.

**Output:** `task`, `agent_steps`, `rag_snippets_used`, `stars`, `review`, `parse_ok`, `raw` (optional).

| Step | `agent_steps` | Code | What happens |
|------|---------------|------|-------------|
| 1 | `yelp_rag_retrieve` *(if index exists)* | `UserModelingService._retrieve_examples` → `TaskAReviewRagIndex.retrieve` | Embed `persona + product` with `LOCAL_EMBEDDING_MODEL`; retrieve top `TASK_A_RAG_TOP_K` snippets for style calibration. |
| 2 | `gemini_generate` | `UserModelingService._generate` | Gemini generates a Nigerian English first-person review and star rating. |
| 3 | `parse_stars_review` | `parse_model_output` | Extract `Stars:` and `Review:`; retry once if parse is incomplete. |

If the RAG index file is missing, step 1 is skipped and `rag_snippets_used` is `0`.

**Build index:** `scripts/build_task_a_review_rag.py`.

---

## Task B — Recommendation

**Endpoint:** `POST /recommendation` (aliases `/task-2`, `/task_b`)

**Input:** `persona`, optional `city` / `state`, `chat_history`, `top_k_retrieval` (default `20`), `top_n_final` (default `5`).

**Output:** `task`, `agent_steps`, `candidates_considered`, `recommendations[]`.

| Step | `agent_steps` | Code | What happens |
|------|---------------|------|-------------|
| 1 | `embedded_persona_context` | `build_query_text` | Build a combined persona + recent chat query string. |
| 2 | `vector_retrieval_top_{K}` | `CatalogIndex.retrieve` | Cosine similarity retrieval from `TASK_B_EMBEDDED_CATALOG` using local embeddings; optional city/state filter. |
| 3 | `gemini_reason_and_rank` | `chat_rank_gemini` | Gemini ranks selected candidates and returns conversational rationales. |

**Build index:** `scripts/build_business_catalog.py` → `scripts/embed_catalog.py`.

---

## Docker build vs container start

| Phase | What runs | What you get |
|-------|-----------|-------------|
| **`docker build`** | Embedder snapshot and JSONL index creation; `SKIP_LOCAL_LLM_HUB_DOWNLOAD=1` keeps the build Gemini-first. | Model files and indexes ready in the image. |
| **Container start** | `STARTUP_PREWARM=all` → warm shared embedder, Task A RAG index, and Task B catalog index. | Startup load happens once, then requests are faster. |
| **Each request** | `asyncio.to_thread` + shared embeddings + Gemini API | Task A/B remain responsive; no local LLM load. |

---

## Reproducibility checklist

1. `cp env.example .env` and set `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
2. Build indexes locally if needed:
   - `python scripts/build_task_a_review_rag.py`
   - `python scripts/build_business_catalog.py`
   - `python scripts/embed_catalog.py`
3. Run the app:
   - `docker compose up`
   - or `uvicorn app.main:app --host 0.0.0.0 --port 8080`
4. Confirm startup logs: `Startup prewarm complete.`
5. Smoke test:
   - `GET /health`
   - `POST /user-modeling`
   - `POST /recommendation` with `top_k_retrieval: 15`, `top_n_final: 5`.

---

## Paper pointers

- **Gemini-first pipeline:** active code paths call Gemini for both Task A and Task B.
- **RAG for Task A:** retrieve real review snippets for style calibration and rating behavior.
- **Two-stage recommendation:** local retrieval scales, followed by persona-conditioned Gemini reranking.
- **Nigerian English:** prompt-level design enforces tone and first-person review voice.
- **Limitations:** API dependency, embedding latency, single worker, and potential query/catalog model mismatch.
