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
    result: dict[str, object] = {"project": "ai-customer-service", "checks": {}}

    turns = [
        "老师，孩子上高中过后成绩下降怎么办？",
        "高一，主要是数学，初中还可以，现在函数和几何跟不上，最近70多分。",
        "他平时作业写得很慢，周二周四晚上可以，周末也能安排一次。",
        "可以，你先让老师联系我吧，手机号是13800138000。",
    ]
    conversation_id = None
    answers: list[str] = []
    actions: list[str] = []
    fallback_reasons: list[str] = []

    for message in turns:
        payload = {"message": message, "model_variant": "aligned"}
        if conversation_id:
            payload["conversation_id"] = conversation_id
        response = client.post("/api/text-chat", json=payload)
        body = response.json() if response.status_code == 200 else {}
        conversation_id = body.get("conversation_id")
        answers.append(str(body.get("answer", "")))
        actions.append(str(body.get("recommended_action", "")))
        fallback_reasons.append(str(body.get("fallback_reason", "")))

    result["checks"]["high_school_decline_flow"] = {
        "ok": (
            bool(conversation_id)
            and "孩子现在高几" in answers[0]
            and "函数和几何" in answers[1]
            and "周二、周四晚上" in answers[2]
            and "稍后我们会安排专人联系您" in answers[3]
            and actions[-1] == "lead_capture"
            and all(reason.startswith("demo_flow_") for reason in fallback_reasons)
        ),
        "conversation_id": conversation_id,
        "actions": actions,
        "fallback_reasons": fallback_reasons,
        "answer_previews": [answer[:80] for answer in answers],
    }

    catalog_cases = [
        ("老师，孩子初二数学基础一般，先建议什么课程？", "同步巩固"),
        ("老师，高二英语阅读和读后续写总丢分怎么办？", "阅读和读后续写"),
        ("老师，初三物理冲刺怎么安排？", "失分点"),
    ]
    catalog_checks = []
    for message, expected in catalog_cases:
        response = client.post("/api/text-chat", json={"message": message})
        body = response.json() if response.status_code == 200 else {}
        answer = str(body.get("answer", ""))
        catalog_checks.append(
            {
                "message": message,
                "ok": expected in answer,
                "fallback_reason": body.get("fallback_reason"),
                "answer_preview": answer[:100],
            }
        )

    result["checks"]["catalog_triggers"] = {
        "ok": all(item["ok"] and str(item["fallback_reason"]).startswith("demo_flow_") for item in catalog_checks),
        "items": catalog_checks,
    }

    result["overall_ok"] = all(check.get("ok") for check in result["checks"].values())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
