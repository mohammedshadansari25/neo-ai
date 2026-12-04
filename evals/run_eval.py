from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Ensure backend/app is importable when invoked from repo root
_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
if _BACKEND_DIR.is_dir() and str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


def load_golden_dataset(dataset_path: Path | None = None) -> list[dict[str, Any]]:
    path = dataset_path or (_REPO_ROOT / "evals" / "golden_dataset.jsonl")
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            cases.append(json.loads(stripped))
    return cases


def compute_recall_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int = 5,
) -> float:
    if not expected_ids:
        return 1.0 if not retrieved_ids[:k] else 0.0
    top_k = set(retrieved_ids[:k])
    hits = sum(1 for eid in expected_ids if eid in top_k)
    return hits / len(expected_ids)


def compute_mrr(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    if not expected_ids:
        return 1.0 if not retrieved_ids else 0.0
    expected_set = set(expected_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in expected_set:
            return 1.0 / rank
    return 0.0


_EVAL_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "current", "do",
        "does", "for", "from", "happens", "how", "in", "is", "it", "of",
        "on", "or", "that", "the", "this", "to", "use", "using", "was",
        "what", "when", "where", "which", "who", "why", "with",
    }
)


def _offline_lexical_score(query: str, content: str) -> float:
    q_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9_]+", query.lower())
        if tok not in _EVAL_STOPWORDS and len(tok) > 1
    ]
    if not q_tokens:
        return 0.0
    doc_lower = content.lower()
    doc_tokens = set(re.findall(r"[a-z0-9_]+", doc_lower))
    hits = 0
    for qt in q_tokens:
        stem = qt[:5] if len(qt) >= 5 else qt
        if qt in doc_tokens or stem in doc_lower or any(dt.startswith(stem) for dt in doc_tokens):
            hits += 1
    return hits / len(q_tokens)


def default_offline_retrieve(
    case: dict[str, Any],
    *,
    k: int = 5,
    min_confidence: float = 0.35,
) -> dict[str, Any]:
    """Deterministic in-memory evaluation of reranking + CRAG rewrite/abstention."""
    from types import SimpleNamespace

    from app.config import get_settings
    from app.services.rag import (
        _get_flashrank_ranker,
        rerank_memories,
        rewrite_query_for_crag,
        score_retrieval_confidence,
    )

    active_seeds = [
        SimpleNamespace(
            id=seed["id"],
            content=seed["content"],
            memory_type=seed.get("memory_type", "semantic"),
        )
        for seed in case.get("seed_memories", [])
        if not seed.get("superseded_by")
    ]
    query = str(case["query"])
    has_flashrank = _get_flashrank_ranker(get_settings().RERANK_MODEL) is not None

    def _rank_and_score(q_text: str) -> tuple[list[Any], float]:
        if has_flashrank:
            ranked_items = rerank_memories(q_text, active_seeds, top_k=k)
            return ranked_items, score_retrieval_confidence(q_text, ranked_items)
        scored = [
            (idx, _offline_lexical_score(q_text, m.content), m)
            for idx, m in enumerate(active_seeds)
        ]
        scored.sort(key=lambda row: (-row[1], row[0]))
        top_score = scored[0][1] if scored else 0.0
        return [row[2] for row in scored[:k]], top_score

    ranked, conf = _rank_and_score(query)
    rewritten = False
    if conf < min_confidence:
        rewritten = True
        rewritten_q = rewrite_query_for_crag(query)
        ranked, conf = _rank_and_score(rewritten_q)

    abstained = len(ranked) == 0 or conf < min_confidence
    retrieved_ids = [] if abstained else [str(m.id) for m in ranked[:k]]
    return {
        "retrieved_ids": retrieved_ids,
        "rewritten": rewritten,
        "abstained": abstained,
        "confidence": round(conf, 4),
    }


def evaluate_dataset(
    cases: list[dict[str, Any]],
    retrieval_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    *,
    k: int = 5,
) -> dict[str, Any]:
    runner = retrieval_fn or (lambda c: default_offline_retrieve(c, k=k))

    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    rewrites = 0
    abstention_total = 0
    abstention_correct = 0
    per_category: dict[str, dict[str, Any]] = {}

    for case in cases:
        outcome = runner(case)
        retrieved_ids = [str(x) for x in outcome.get("retrieved_ids", [])]
        expected_ids = [str(x) for x in case.get("expected_memory_ids", [])]
        expected_abstain = bool(case.get("expected_abstain", False))
        abstained = bool(outcome.get("abstained", False))
        rewritten = bool(outcome.get("rewritten", False))

        if rewritten:
            rewrites += 1

        if expected_abstain:
            abstention_total += 1
            if abstained:
                abstention_correct += 1
        else:
            recall_scores.append(compute_recall_at_k(retrieved_ids, expected_ids, k=k))
            mrr_scores.append(compute_mrr(retrieved_ids, expected_ids))

        cat = str(case.get("category", "unknown"))
        bucket = per_category.setdefault(
            cat, {"total": 0, "rewrites": 0, "recalls": [], "mrrs": [], "abstention_hits": 0}
        )
        bucket["total"] += 1
        if rewritten:
            bucket["rewrites"] += 1
        if expected_abstain:
            if abstained:
                bucket["abstention_hits"] += 1
        else:
            bucket["recalls"].append(compute_recall_at_k(retrieved_ids, expected_ids, k=k))
            bucket["mrrs"].append(compute_mrr(retrieved_ids, expected_ids))

    category_summary: dict[str, dict[str, Any]] = {}
    for cat, b in per_category.items():
        category_summary[cat] = {
            "total": b["total"],
            "recall_at_k": round(sum(b["recalls"]) / len(b["recalls"]), 4) if b["recalls"] else None,
            "mrr": round(sum(b["mrrs"]) / len(b["mrrs"]), 4) if b["mrrs"] else None,
            "rewrite_rate": round(b["rewrites"] / b["total"], 4),
            "abstention_hits": b["abstention_hits"],
        }

    total_cases = len(cases)
    return {
        "total_cases": total_cases,
        "k": k,
        "recall_at_k": round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0,
        "mrr": round(sum(mrr_scores) / len(mrr_scores), 4) if mrr_scores else 0.0,
        "crag_rewrite_rate": round(rewrites / total_cases, 4) if total_cases else 0.0,
        "abstention_accuracy": (
            round(abstention_correct / abstention_total, 4) if abstention_total else 0.0
        ),
        "by_category": category_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Neo AI Golden Dataset evaluation.")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to golden_dataset.jsonl")
    parser.add_argument("--k", type=int, default=5, help="Top-K cutoff for Recall@K")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    cases = load_golden_dataset(args.dataset)
    report = evaluate_dataset(cases, k=args.k)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
