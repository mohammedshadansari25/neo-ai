import importlib.util
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest


def _resolve_eval_file(filename: str) -> Path | None:
    candidates = [
        Path(__file__).resolve().parents[3] / "evals" / filename,
        Path("/app/evals") / filename,
        Path("evals") / filename,
        Path("/evals") / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _load_run_eval() -> ModuleType:
    run_eval_path = _resolve_eval_file("run_eval.py")
    if run_eval_path is None:
        pytest.skip("evals/run_eval.py not present in this environment")
    spec = importlib.util.spec_from_file_location("evals.run_eval", run_eval_path)
    if spec is None or spec.loader is None:
        pytest.skip("Unable to load evals/run_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_golden_dataset_schema_and_category_balance() -> None:
    run_eval = _load_run_eval()
    dataset_path = _resolve_eval_file("golden_dataset.jsonl")
    if dataset_path is None:
        pytest.skip("evals/golden_dataset.jsonl not present in this environment")
    cases = run_eval.load_golden_dataset(dataset_path)
    assert len(cases) == 30

    required_keys = {
        "id",
        "category",
        "query",
        "seed_memories",
        "expected_memory_ids",
        "expected_abstain",
        "notes",
    }
    for case in cases:
        assert required_keys.issubset(case.keys())
        assert isinstance(case["query"], str) and case["query"].strip()
        assert isinstance(case["seed_memories"], list) and len(case["seed_memories"]) >= 2

    counts = Counter(case["category"] for case in cases)
    assert counts == {
        "direct_factual_recall": 6,
        "multi_hop_synthesis": 6,
        "conflict_superseded_resolution": 6,
        "proactive_open_loop_awareness": 6,
        "out_of_scope_abstention": 6,
    }


def test_eval_metric_helpers_exact_math() -> None:
    run_eval = _load_run_eval()
    assert run_eval.compute_recall_at_k(["m1", "m2", "m3"], ["m1", "m4"], k=2) == 0.5
    assert run_eval.compute_recall_at_k(["m1", "m2"], ["m1", "m2"], k=2) == 1.0
    assert run_eval.compute_mrr(["m0", "m2", "m1"], ["m1", "m2"]) == 0.5
    assert run_eval.compute_mrr(["m0", "m3"], ["m1"]) == 0.0

    cases = [
        {
            "id": "c1",
            "category": "direct_factual_recall",
            "query": "q1",
            "seed_memories": [],
            "expected_memory_ids": ["m1"],
            "expected_abstain": False,
        },
        {
            "id": "c2",
            "category": "out_of_scope_abstention",
            "query": "q2",
            "seed_memories": [],
            "expected_memory_ids": [],
            "expected_abstain": True,
        },
    ]

    def fake_runner(case: dict[str, object]) -> dict[str, object]:
        if case["id"] == "c1":
            return {"retrieved_ids": ["m0", "m1"], "rewritten": False, "abstained": False}
        return {"retrieved_ids": [], "rewritten": True, "abstained": True}

    summary = run_eval.evaluate_dataset(cases, retrieval_fn=fake_runner, k=5)
    assert summary["total_cases"] == 2
    assert summary["recall_at_k"] == 1.0
    assert summary["mrr"] == 0.5
    assert summary["crag_rewrite_rate"] == 0.5
    assert summary["abstention_accuracy"] == 1.0
