from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.app.rag import RAGService  # pylint: disable=import-error

    service = RAGService()
    cases = json.loads((project_root / "eval" / "retrieval_eval_cases.json").read_text(encoding="utf-8-sig"))
    dense_weights = [0.35, 0.5, 0.65, 0.8]
    rounds = 2

    summaries: list[dict[str, object]] = []

    for weight in dense_weights:
        case_results: list[dict[str, object]] = []
        latency_values: list[float] = []
        keyword_hits = 0
        kb_hits = 0
        relaxed_hits = 0

        for case in cases:
            for round_index in range(1, rounds + 1):
                started_at = time.perf_counter()
                documents, kb_hit, filters = service.retrieve(case["query"], dense_weight_override=weight)
                elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
                combined_text = "\n".join(item["content"] for item in documents)
                keyword_hit = all(keyword in combined_text for keyword in case["expected_keywords"])

                latency_values.append(elapsed_ms)
                keyword_hits += 1 if keyword_hit else 0
                kb_hits += 1 if kb_hit else 0
                relaxed_hits += 1 if filters.get("filter_relaxed") else 0

                case_results.append(
                    {
                        "id": case.get("id"),
                        "category": case.get("category"),
                        "round": round_index,
                        "dense_weight": weight,
                        "kb_hit": kb_hit,
                        "keyword_hit": keyword_hit,
                        "elapsed_ms": elapsed_ms,
                        "filter_relaxed": bool(filters.get("filter_relaxed")),
                        "top_result_preview": documents[0]["content"][:120] if documents else "",
                    }
                )

        total_samples = len(case_results)
        summaries.append(
            {
                "dense_weight": weight,
                "total_samples": total_samples,
                "keyword_hit_rate": round((keyword_hits / total_samples * 100) if total_samples else 0.0, 2),
                "kb_hit_rate": round((kb_hits / total_samples * 100) if total_samples else 0.0, 2),
                "filter_relaxed_rate": round((relaxed_hits / total_samples * 100) if total_samples else 0.0, 2),
                "avg_elapsed_ms": round(statistics.mean(latency_values), 2) if latency_values else 0.0,
                "min_elapsed_ms": round(min(latency_values), 2) if latency_values else 0.0,
                "max_elapsed_ms": round(max(latency_values), 2) if latency_values else 0.0,
                "results": case_results,
            }
        )

    ranked = sorted(
        summaries,
        key=lambda item: (
            -float(item["keyword_hit_rate"]),
            float(item["avg_elapsed_ms"]),
        ),
    )

    output = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "rounds_per_case": rounds,
        "candidate_dense_weights": dense_weights,
        "recommended_dense_weight": ranked[0]["dense_weight"] if ranked else None,
        "summaries": summaries,
    }

    output_path = project_root / "benchmarks" / "dense_weight_eval_2026-04-08.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
