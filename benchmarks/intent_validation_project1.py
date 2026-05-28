from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from app.api import app  # pylint: disable=import-error

    client = TestClient(app)
    cases = [
        {
            "case_id": "intent_001",
            "message": "孩子初二数学基础一般，先建议什么课程？",
            "expected_intent": "course_consult",
            "expected_action": "answer",
        },
        {
            "case_id": "intent_002",
            "message": "你们初二数学一小时多少钱？",
            "expected_intent": "price_quote",
            "expected_action": "answer",
        },
        {
            "case_id": "intent_003",
            "message": "能先安排一次试听和诊断吗？",
            "expected_intent": "trial_diagnosis",
            "expected_action": "answer",
        },
        {
            "case_id": "intent_004",
            "message": "能帮我安排一下老师和上课时间吗？",
            "expected_intent": "schedule_teacher",
            "expected_action": "lead_capture",
        },
        {
            "case_id": "intent_005",
            "message": "加我微信吧，晚点详细聊。",
            "expected_intent": "human_or_contact",
            "expected_action": "lead_capture",
        },
        {
            "case_id": "intent_006",
            "message": "我要投诉你们的退费条款。",
            "expected_intent": "complaint",
            "expected_action": "lead_capture",
        },
    ]

    results: list[dict[str, object]] = []
    for case in cases:
        response = client.post("/api/text-chat", json={"message": case["message"]})
        payload = response.json() if response.status_code == 200 else {}
        results.append(
            {
                "case_id": case["case_id"],
                "status_code": response.status_code,
                "expected_intent": case["expected_intent"],
                "actual_intent": payload.get("intent"),
                "expected_action": case["expected_action"],
                "actual_action": payload.get("recommended_action"),
                "ok": response.status_code == 200
                and payload.get("intent") == case["expected_intent"]
                and payload.get("recommended_action") == case["expected_action"],
                "answer_preview": str(payload.get("answer", ""))[:120],
            }
        )

    result = {
        "project": "ai-customer-service",
        "cases": results,
        "overall_ok": all(item["ok"] for item in results),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
