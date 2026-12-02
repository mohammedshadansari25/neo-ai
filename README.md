# Neo AI V1

Neo AI is a modular monolith with a React + TypeScript + Vite frontend and a
FastAPI backend. PostgreSQL with pgvector stores application data and embeddings;
Redis supports rate limiting and event streams; a Celery worker runs capture and
memory-extraction jobs.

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
