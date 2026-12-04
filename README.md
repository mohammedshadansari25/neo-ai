# Neo AI V1

Neo AI is a modular monolith with a React + TypeScript + Vite frontend and a
FastAPI backend. PostgreSQL with pgvector stores application data and embeddings;
Redis supports rate limiting and event streams; a Celery worker runs capture and
memory-extraction jobs.

## V1.1 Architecture Highlights

- **Retrieval & Reranking:** Hybrid `pgvector` HNSW (`strict_order`) + PostgreSQL FTS fused via RRF (`k=60`), followed by `FlashRank` cross-encoder reranking (with offline lexical fallback), Corrective RAG (1-retry query rewrite + abstention), and a `3,500`-token context budget.
- **Hardening & Telemetry:** Per-model/embedding `CircuitBreaker` (`CLOSED` / `OPEN` / `HALF_OPEN`), `MemorySource` provenance tracking, scanned-PDF Vision OCR fallback, `< 0.75` `needs_review` capture queue, stale-run reaper, `Last-Event-ID` SSE replay, and structured `Error X-Ray` crash logging.
- **Proactive Engine:** Idempotent post-capture triggers (`evaluate_post_capture_triggers`), hourly `Celery Beat` scanner (48h deadlines, 72h stalled goals), and `GET /api/dashboard/briefing`.
- **Golden Dataset Evals:** 30-case evaluation suite (`evals/golden_dataset.jsonl`) runnable via `make eval` (`python -m evals.run_eval`).

## Local development

1. Copy `.env.example` to `.env` and set a private JWT secret and any provider API
   keys you plan to use. Do not commit `.env`.
2. Start the services with `docker compose up -d --build`.
3. Apply database migrations with `docker compose exec backend alembic upgrade head`.
4. In a separate terminal, start the frontend with `cd frontend`, `npm install`,
   and `npm run dev`.
5. Open the frontend at `http://localhost:5173` and the API at
   `http://localhost:8000`. Check `/health/live` for liveness and `/health/ready`
   for PostgreSQL and Redis readiness.

## Verification

Run backend checks from the repository root:

```powershell
docker compose exec backend ruff check app tests
docker compose exec backend pytest -v
docker compose exec backend pytest -v tests/backend/test_hardening.py
make eval
```

Synchronize the API contract and frontend types with:

```powershell
make openapi
make gen-types
```

Run frontend checks from `frontend/`:

```powershell
npm install
npm run typecheck
npm run build
```
