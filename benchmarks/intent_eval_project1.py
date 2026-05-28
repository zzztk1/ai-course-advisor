from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient


def _build_summary(rows: list[dict[str, object]], key: str) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)

    summary: list[dict[str, object]] = []
    for group_key, items in sorted(grouped.items()):
        total = len(items)
        ok_count = sum(1 for item in items if item["ok"])
        summary.append(
            {
                key: group_key,
                "total_cases": total,
                "pass_rate": round((ok_count / total * 100) if total else 0.0, 2),
            }
        )
    return summary


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from app.api import app  # pylint: disable=import-error

    cases = json.loads((project_root / "eval" / "intent_eval_cases.json").read_text(encoding="utf-8"))
    client = TestClient(app)

    results: list[dict[str, object]] = []
    for case in cases:
        response = client.post("/api/text-chat", json={"message": case["message"]})
        payload = response.json() if response.status_code == 200 else {}
        row = {
            "case_id": case["case_id"],
            "expected_intent": case["expected_intent"],
            "actual_intent": payload.get("intent"),
            "expected_action": case["expected_action"],
            "actual_action": payload.get("recommended_action"),
            "status_code": response.status_code,
            "ok": response.status_code == 200
            and payload.get("intent") == case["expected_intent"]
            and payload.get("recommended_action") == case["expected_action"],
            "message": case["message"],
            "answer_preview": str(payload.get("answer", ""))[:120],
        }
        results.append(row)

    output = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "dataset": "intent_eval_cases.json",
        "total_cases": len(results),
        "overall_pass_rate": round((sum(1 for item in results if item["ok"]) / len(results) * 100) if results else 0.0, 2),
        "intent_summary": _build_summary(results, "expected_intent"),
        "badcases_preview": [item for item in results if not item["ok"]][:20],
        "results": results,
    }

    output_path = project_root / "benchmarks" / "intent_eval_2026-04-09.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if output["overall_pass_rate"] == 100.0 else 1


if __name__ == "__main__":
    raise SystemExit(run())
