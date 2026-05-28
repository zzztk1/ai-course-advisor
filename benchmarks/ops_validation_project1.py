from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "src"
    sys.path.insert(0, str(src_dir))

    from app.api import app  # pylint: disable=import-error

    client = TestClient(app)
    result: dict[str, object] = {"project": "ai-customer-service", "checks": {}}

    text_response = client.post(
        "/api/text-chat",
        json={"message": "我想咨询初二数学同步巩固班怎么安排？"},
    )
    text_payload = text_response.json() if text_response.status_code == 200 else {}
    conversation_id = text_payload.get("conversation_id")
    result["checks"]["seed_conversation"] = {
        "status_code": text_response.status_code,
        "ok": text_response.status_code == 200 and bool(conversation_id),
        "conversation_id": conversation_id,
        "intent": text_payload.get("intent"),
        "recommended_action": text_payload.get("recommended_action"),
    }

    feedback_response = client.post(
        "/api/feedback",
        json={
            "conversation_id": conversation_id,
            "stars": 4,
            "feedback": "课程建议比较清楚，但希望语音识别还能更稳一点。",
            "trigger": "ops_validation",
        },
    )
    feedback_payload = feedback_response.json() if feedback_response.status_code == 200 else {}
    result["checks"]["feedback_submit"] = {
        "status_code": feedback_response.status_code,
        "ok": feedback_response.status_code == 200
        and bool(feedback_payload.get("feedback_id"))
        and feedback_payload.get("feedback_count", 0) >= 1,
        "feedback_id": feedback_payload.get("feedback_id"),
        "feedback_category": feedback_payload.get("feedback_category"),
        "avg_stars": feedback_payload.get("avg_stars"),
    }

    lead_capture_response = client.post(
        "/api/text-chat",
        json={"message": "能直接给我安排老师和时间吗？最好晚点电话联系我。"},
    )
    lead_capture_payload = lead_capture_response.json() if lead_capture_response.status_code == 200 else {}
    result["checks"]["lead_capture_seed"] = {
        "status_code": lead_capture_response.status_code,
        "ok": lead_capture_response.status_code == 200
        and lead_capture_payload.get("recommended_action") == "lead_capture",
        "intent": lead_capture_payload.get("intent"),
        "recommended_action": lead_capture_payload.get("recommended_action"),
    }

    dashboard = client.get("/api/admin/dashboard?limit=8")
    dashboard_payload = dashboard.json() if dashboard.status_code == 200 else {}
    recent_feedback = dashboard_payload.get("recent_feedback", [])
    recent_leads = dashboard_payload.get("recent_lead_captures", [])
    recent_conversations = dashboard_payload.get("recent_conversations", [])
    result["checks"]["admin_dashboard"] = {
        "status_code": dashboard.status_code,
        "ok": dashboard.status_code == 200
        and "total_conversations" in dashboard_payload
        and len(recent_feedback) >= 1
        and len(recent_leads) >= 1
        and len(recent_conversations) >= 1,
        "total_conversations": dashboard_payload.get("total_conversations"),
        "satisfaction_count": dashboard_payload.get("satisfaction_count"),
        "lead_capture_count": dashboard_payload.get("lead_capture_count"),
        "recent_feedback_count": len(recent_feedback),
        "recent_lead_capture_count": len(recent_leads),
    }

    result["overall_ok"] = all(check.get("ok") for check in result["checks"].values())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
