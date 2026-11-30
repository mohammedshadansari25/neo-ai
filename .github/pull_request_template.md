## Summary
<!-- Describe what changed and why. -->

Closes #

## Security & Architecture Checklist
- [ ] All DB queries and Redis streams are scoped to `current_user.id`
- [ ] Request/response schemas and `401`/`422` edge cases are covered
- [ ] `shared/openapi.json` and `frontend/src/api/schema.d.ts` are synced (if API changed)
- [ ] No secrets, `.env` values, or raw internal stack traces in code or responses

## Verification
- [ ] `docker compose exec backend ruff check app tests`
- [ ] `docker compose exec backend pytest -v`
- [ ] `cd frontend && npm run typecheck && npm run build`
