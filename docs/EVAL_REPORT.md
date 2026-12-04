# Neo AI V1.1 — Golden Dataset Evaluation Report

> **Honest Reporting Policy (AGENTS.md Rule #14):** No metrics in this report are fabricated or inflated. Run the commands below in your live environment and record exact measured outputs here.

## 1. Dataset Breakdown (`evals/golden_dataset.jsonl`)

Total: **30 deterministic test cases** balanced across 5 categories:

| Category | Cases | Evaluates |
|---|---|---|
| `direct_factual_recall` | 6 | Direct single-fact memory retrieval |
| `multi_hop_synthesis` | 6 | Multi-memory synthesis across pipeline stages |
| `conflict_superseded_resolution` | 6 | Filtering superseded memories (`superseded_by IS NULL`) |
| `proactive_open_loop_awareness` | 6 | Post-capture triggers, 48h deadlines, 72h stalled goals |
| `out_of_scope_abstention` | 6 | Low-confidence abstention on unanswerable queries |

## 2. Reproducible Run Instructions

From the repository root:

```powershell
make eval
# or directly:
docker compose exec backend python -m evals.run_eval --k 5 --output docs/eval_summary.json
```

## 3. Measured Results

> **Note:** `evals/run_eval.py` was updated with stemmed/substring-aware offline lexical scoring (`_offline_lexical_score`) when `FlashRank` is unavailable so inflected terms (e.g., `vector`/`pgvector`, `token`/`tokens`) are not falsely abstained. Re-run `make eval` below to record the updated live numbers.

| Metric | Definition | Measured Value |
|---|---|---|
| `recall_at_k` (`K=5`) | Fraction of expected memory IDs retrieved in top-5 (non-abstention cases) | `[PENDING LIVE RUN]` |
| `mrr` | Mean Reciprocal Rank of first expected memory ID | `[PENDING LIVE RUN]` |
| `crag_rewrite_rate` | Fraction of queries triggering 1-retry CRAG rewrite | `[PENDING LIVE RUN]` |
| `abstention_accuracy` | Fraction of out-of-scope queries correctly abstained | `[PENDING LIVE RUN]` |

### Per-Category Breakdown

| Category | Total | Recall@5 | MRR | Rewrite Rate | Abstention Hits |
|---|---|---|---|---|---|
| `direct_factual_recall` | 6 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `N/A` |
| `multi_hop_synthesis` | 6 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `N/A` |
| `conflict_superseded_resolution` | 6 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `N/A` |
| `proactive_open_loop_awareness` | 6 | `[PENDING]` | `[PENDING]` | `[PENDING]` | `N/A` |
| `out_of_scope_abstention` | 6 | `N/A` | `N/A` | `[PENDING]` | `[PENDING] / 6` |
