from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient


def _percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * ratio))))
    return float(ordered[index])


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from app.api import app  # pylint: disable=import-error

    client = TestClient(app)
    cases = json.loads((project_root / "eval" / "latency_eval_cases.json").read_text(encoding="utf-8"))
    rounds = 2

    results: list[dict[str, object]] = []
    api_elapsed_values: list[float] = []
    server_elapsed_values: list[float] = []
    intent_elapsed_values: list[float] = []
    retrieval_elapsed_values: list[float] = []
    generation_elapsed_values: list[float] = []

    for case in cases:
        for round_index in range(1, rounds + 1):
            started_at = time.perf_counter()
            response = client.post(
                "/api/text-chat",
                json={
                    "message": case["message"],
                    "model_variant": "aligned",
                    "dense_weight": 0.65,
                },
            )
            api_elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
            payload = response.json() if response.status_code == 200 else {}
            server_elapsed_ms = float(payload.get("response_time_ms", 0))
            timing_breakdown = payload.get("timing_breakdown", {}) or {}
            api_elapsed_values.append(api_elapsed_ms)
            server_elapsed_values.append(server_elapsed_ms)
            intent_elapsed_values.append(float(timing_breakdown.get("intent_ms", 0)))
            retrieval_elapsed_values.append(float(timing_breakdown.get("retrieval_ms", 0)))
            generation_elapsed_values.append(float(timing_breakdown.get("generation_ms", 0)))
            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "round": round_index,
                    "status_code": response.status_code,
                    "intent": payload.get("intent"),
                    "recommended_action": payload.get("recommended_action"),
                    "kb_hit": payload.get("kb_hit"),
                    "api_elapsed_ms": api_elapsed_ms,
                    "server_elapsed_ms": server_elapsed_ms,
                    "timing_breakdown": timing_breakdown,
                    "answer_preview": str(payload.get("answer", ""))[:120],
                }
            )

    summary = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "rounds_per_case": rounds,
        "total_samples": len(results),
        "api_elapsed_ms": {
            "avg": round(statistics.mean(api_elapsed_values), 2) if api_elapsed_values else 0.0,
            "p50": round(_percentile(api_elapsed_values, 0.50), 2),
            "p95": round(_percentile(api_elapsed_values, 0.95), 2),
        },
        "server_elapsed_ms": {
            "avg": round(statistics.mean(server_elapsed_values), 2) if server_elapsed_values else 0.0,
            "p50": round(_percentile(server_elapsed_values, 0.50), 2),
            "p95": round(_percentile(server_elapsed_values, 0.95), 2),
        },
        "timing_breakdown_avg_ms": {
            "intent_ms": round(statistics.mean(intent_elapsed_values), 2) if intent_elapsed_values else 0.0,
            "retrieval_ms": round(statistics.mean(retrieval_elapsed_values), 2) if retrieval_elapsed_values else 0.0,
            "generation_ms": round(statistics.mean(generation_elapsed_values), 2) if generation_elapsed_values else 0.0,
        },
        "results": results,
    }

    output_path = project_root / "benchmarks" / "latency_eval_2026-04-08.json"
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
