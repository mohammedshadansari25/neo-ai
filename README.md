# Neo AI (V1.1)

A local-first, multi-tenant memory and execution engine (`React 19 / TypeScript / Vite`, `FastAPI`, `PostgreSQL 17 + pgvector`, `Redis 7`, `Celery + Beat`, `LangGraph`). It turns raw dumps (text, URLs, PDFs, images) into conflict-resolved memories, proactive open loops, and human-gated agent actions.

Most RAG wrappers break the moment they leave a notebook. Neo fixes four specific failure modes:

- **Stale/contradictory facts poisoning retrieval** -> temporal `supersede` chains (`WHERE superseded_by IS NULL AND deleted_at IS NULL`) + `MemorySource` provenance (`page_number`, `chunk_index`, `excerpt`, origin `capture | agent | manual`).
- **Single-shot vector search hallucinating on edge cases** -> `pgvector` HNSW (`SET LOCAL hnsw.iterative_scan = 'strict_order'`) + PostgreSQL `tsvector` FTS + RRF (`k=60`) + `FlashRank` cross-encoder reranking + Corrective RAG (1-retry query rewrite + hard abstention).
- **Autonomous agents mutating state unchecked** -> LangGraph `interrupt()` human approval gate + `SELECT ... FOR UPDATE` row locks + deterministic SHA-256 `idempotency_key` + postcondition DB verification.
- **Passive apps waiting for you to ask** -> idempotent post-capture triggers + hourly `Celery Beat` scanner (`<= 48h` deadlines, `>= 72h` stalled goals) feeding `GET /api/dashboard/briefing`.

---

## Architecture & Data Flow

```text
+-----------------------------------------------------------------------------------+
|                        Frontend (React 19 + TypeScript + Vite)                    |
|  Workspace Briefing | Capture + Review Queue | Memory Explorer | Agent | Traces   |
|  Types: openapi-typescript (shared/openapi.json -> frontend/src/api/schema.d.ts)  |
+-----------------------------------------+-----------------------------------------+
                                          | REST + fetch() ReadableStream SSE
                                          v
+-----------------------------------------------------------------------------------+
|                            Backend API (FastAPI Async)                            |
|  JWT Auth (15m + HttpOnly refresh) | RequestID & Redis RateLimit | Error X-Ray    |
+-------+-------------------------+-------------------------------+-----------------+
        |                         |                               |
        | Capture                 | Hybrid Retrieval              | Agent Workflow
        v                         v                               v
+-------------------+   +---------------------------+   +---------------------------+
| Celery + Beat     |   | RAG / CRAG (rag.py)       |   | LangGraph StateGraph      |
| - extract_item    |   | - pgvector HNSW           |   | - AsyncPostgresSaver      |
|   Vision OCR      |   |   (strict_order)          |   | - memory_retrieval (CRAG) |
|   Pydantic repair |   | - Postgres tsvector FTS   |   | - synthesis_planning      |
|   <0.75 review    |   | - RRF fusion (k=60)       |   | - interrupt() human gate  |
|   MemorySource    |   | - FlashRank reranker      |   | - SELECT FOR UPDATE +     |
|   post-capture    |   | - CRAG 1-retry + abstain  |   |   SHA-256 idempotency     |
|   OpenLoop trigger|   | - 3,500-token budget      |   +-------------+-------------+
| - hourly scan     |   +-------------+-------------+                 |
|   48h deadlines   |                 |                               |
|   72h stalled     |                 v                               v
+---------+---------+   +-----------------------------------------------------------+
          |             | PostgreSQL 17 (pgvector) + Redis 7 (Streams / Broker)     |
          +------------>| - 10 core tables + Alembic (0001..0003)                   |
                        | - neo:events:{user_id} SSE + Last-Event-ID XRANGE replay  |
                        +-----------------------------------------------------------+
```

- **Ingestion (`POST /api/capture/{text|url|file}` -> Celery -> SSE):** Validates URLs (SSRF blocklist) and file headers (magic bytes), deduplicates by SHA-256, runs `extract_item` (`SyncSessionLocal` + `NullPool`) with `pymupdf` + `Pillow` + `VISION_MODEL` OCR fallback and 1-shot Pydantic self-repair, parks `< 0.75` confidence items in `needs_review` (`POST /api/capture/{item_id}/review`), writes `Memory` + `MemorySource` rows, fires post-capture `OpenLoop` triggers, and pushes events to Redis Streams.
- **Retrieval (`POST /api/memories/search` & Agent `node_memory_retrieval`):** Runs HNSW (`strict_order`) + `tsvector` FTS over active tenant-scoped rows, fuses via RRF (`k=60`), reranks with `FlashRank` (offline lexical fallback if unavailable), triggers 1-retry CRAG query rewrite/abstention below threshold, and packs context under `3,500` tokens.
- **Agent Gate (`POST /api/agent/start` -> `/resume`):** Sequential LangGraph `StateGraph` backed by `AsyncPostgresSaver` halts mutating actions at `interrupt()`, resumes under `SELECT ... FOR UPDATE` with SHA-256 idempotency checks, and verifies DB postconditions.
- **Proactive Loop (`evaluate_post_capture_triggers` + `scan_proactive_triggers` -> `GET /api/dashboard/briefing`):** Post-capture hooks create deterministic `OpenLoop` rows; hourly `Celery Beat` scans `<= 48h` deadlines and `>= 72h` stalled goals with `Redis SET NX EX 7200` deduplication.

---

## Production Invariants

- **Strict Tenant Isolation:** `user_id` comes exclusively from JWT (`get_current_user`)—never from request bodies. Every DB, vector, and file query is scoped by `user_id`; cross-tenant lookups return `404 Not Found`.
- **Input & Perimeter Guards:** `validate_ssrf` blocks loopback, link-local, RFC1918, and non-HTTP(S) schemes; `validate_file_magic` enforces PDF, PNG, JPEG, and WebP headers.
- **Circuit Breakers:** Per-model and embedding `CircuitBreaker` (`CLOSED -> OPEN -> HALF_OPEN`, threshold 5, 30s cooldown) wraps `llm_gateway.py`, `embedder.py`, and `worker/extraction.py`.
- **Error X-Ray & Trace Accounting:** `backend/app/core/xray.py` logs throttled, app-frame-filtered JSON crash telemetry on unhandled `500`s and Celery `task_failure` signals while passing LangGraph `GraphInterrupt` / `NodeInterrupt` through untouched. Secrets (`sk-...`, `tvly-...`, `AIza...`, Bearer tokens, DSNs) are redacted from both `agent_traces` and crash logs; `agent_traces` records `model_used`, `tokens_in`, `tokens_out`, `latency_ms`, and `cost_usd`.
- **Resilient Streaming & Reaper:** `GET /api/events/stream` replays missed events via Redis `XRANGE` from `Last-Event-ID`; `reap_stale_agent_runs` marks stalled `running`/`resuming` runs as `failed`.
- **Single-Source-of-Truth Contracts:** FastAPI Pydantic v2 -> `shared/openapi.json` (`make openapi`) -> `frontend/src/api/schema.d.ts` (`make gen-types`).

---

## Eval Receipts (Golden Dataset V1.1)

Measured across the 30-question Golden Dataset (`evals/golden_dataset.jsonl`, 6 cases per category; `docs/EVAL_REPORT.md`):

| Metric | Measured Value |
|---|---|
| Overall `Recall@5` | `0.7083` |
| Overall `MRR` | `0.6875` |
| `CRAG Rewrite Rate` | `0.4333` |
| `Abstention Accuracy` | `1.0000` (`6 / 6`) |

**The honest read:** `100%` abstention on out-of-scope traps and strict `superseded_by IS NULL` filtering work out of the box, while **Multi-Hop Synthesis (`0.1667` Recall@5)** is the exact bottleneck exposed by single-pass retrieval—making iterative sub-query decomposition the #1 target for V1.2.

Reproduce locally:

```powershell
docker compose exec backend python -m evals.run_eval
```

---

## Repo Map

```text
neo-ai/
├── backend/
│   ├── alembic/versions/       # 0001_initial_schema, 0002_memory_embedding_trigger, 0003_tenant_composite_indexes
│   ├── app/
│   │   ├── api/routes/         # auth, capture, dashboard, events, goals, memories, agent, traces
│   │   ├── core/               # circuit_breaker, guards, middleware, security, xray
│   │   ├── db/                 # SQLAlchemy 2.0 models + separated async/sync sessions
│   │   ├── schemas/            # Pydantic v2 request/response contracts
│   │   ├── services/           # agent_graph, embedder, llm_gateway, proactive, rag
│   │   └── worker/             # celery_app (worker + beat) & extraction pipeline
│   └── tests/                  # backend unit/integration suites + Day 0 spikes
├── frontend/                   # React 19 + TypeScript + Vite Command Center UI
├── evals/                      # 30-question golden_dataset.jsonl + run_eval.py
├── shared/                     # Exported OpenAPI 3.1 contract (openapi.json)
├── docs/                       # EVAL_REPORT.md
├── docker-compose.yml          # postgres (pgvector:pg17), redis:7-alpine, backend, worker
└── Makefile                    # up, down, migrate, test-backend, openapi, gen-types, eval
```

---

## 60-Second Local Spin-Up

1. Copy `.env.example` to `.env` and set `JWT_SECRET_KEY` plus any provider keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `TAVILY_API_KEY`). Never commit `.env`.
2. Start backend services and run migrations:
   ```powershell
   docker compose up -d --build
   docker compose exec backend alembic upgrade head
   ```
3. Start the frontend:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
4. Endpoints: Frontend `http://localhost:5173` · API `http://localhost:8000` · OpenAPI `/docs` · Probes `/health/live`, `/health/ready`.

---

## Verification Commands

```powershell
# Backend lint & full test suite (85 tests)
docker compose exec backend ruff check app tests
docker compose exec backend pytest -v

# Migration rollback check
docker compose exec backend alembic downgrade -1 && docker compose exec backend alembic upgrade head

# Contract sync (OpenAPI -> TypeScript)
make openapi
make gen-types

# Frontend typecheck & production build
cd frontend
npm run typecheck
npm run build
```
