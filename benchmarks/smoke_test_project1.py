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

    health = client.get("/health")
    result["checks"]["health"] = {
        "status_code": health.status_code,
        "payload": health.json(),
        "ok": health.status_code == 200 and health.json().get("status") == "ok",
    }

    root = client.get("/")
    root_content_type = root.headers.get("content-type", "")
    root_payload = {}
    root_mode = "json"
    root_ok = False
    if root.status_code == 200:
        if "application/json" in root_content_type:
            root_payload = root.json()
            root_ok = root_payload.get("docs") == "/docs"
        else:
            root_mode = "html"
            root_ok = "<!doctype html>" in root.text.lower() or "<div id=\"root\">" in root.text.lower()
    result["checks"]["root"] = {
        "status_code": root.status_code,
        "ok": root.status_code == 200 and root_ok,
        "mode": root_mode,
        "docs": root_payload.get("docs"),
    }

    swagger = client.get("/docs")
    result["checks"]["swagger_docs"] = {
        "status_code": swagger.status_code,
        "ok": swagger.status_code == 200 and "Swagger UI" in swagger.text,
    }

    openapi = client.get("/openapi.json")
    openapi_payload = openapi.json() if openapi.status_code == 200 else {}
    result["checks"]["openapi"] = {
        "status_code": openapi.status_code,
        "ok": openapi.status_code == 200 and "/api/text-chat" in openapi_payload.get("paths", {}),
        "path_count": len(openapi_payload.get("paths", {})),
    }

    text_chat = client.post(
        "/api/text-chat",
        json={
            "message": "我家孩子初二数学基础一般，先建议什么课程？",
            "model_variant": "aligned",
            "dense_weight": 0.65,
        },
    )
    text_payload = text_chat.json() if text_chat.status_code == 200 else {}
    result["checks"]["text_chat"] = {
        "status_code": text_chat.status_code,
        "ok": text_chat.status_code == 200
        and bool(text_payload.get("conversation_id"))
        and text_payload.get("model_variant") == "aligned"
        and bool(text_payload.get("intent")),
        "kb_hit": text_payload.get("kb_hit"),
        "intent": text_payload.get("intent"),
        "recommended_action": text_payload.get("recommended_action"),
        "response_time_ms": text_payload.get("response_time_ms"),
        "model_variant": text_payload.get("model_variant"),
        "dense_weight_used": text_payload.get("dense_weight_used"),
        "answer_preview": str(text_payload.get("answer", ""))[:120],
    }

    validation_error = client.post(
        "/api/text-chat",
        json={"message": "test", "dense_weight": 1.5},
    )
    validation_payload = validation_error.json() if validation_error.status_code == 422 else {}
    result["checks"]["validation_error_shape"] = {
        "status_code": validation_error.status_code,
        "ok": validation_error.status_code == 422
        and validation_payload.get("success") is False
        and validation_payload.get("error", {}).get("code") == "validation_error",
        "error_code": validation_payload.get("error", {}).get("code"),
    }

    metrics = client.get("/api/conversation-metrics")
    metrics_payload = metrics.json() if metrics.status_code == 200 else {}
    result["checks"]["conversation_metrics"] = {
        "status_code": metrics.status_code,
        "ok": metrics.status_code == 200 and "total_conversations" in metrics_payload,
        "total_conversations": metrics_payload.get("total_conversations"),
        "kb_hit_rate": metrics_payload.get("kb_hit_rate"),
    }

    missing_trace = client.get("/api/retrieval-trace/trace_missing_for_smoke")
    missing_trace_payload = missing_trace.json() if missing_trace.status_code == 404 else {}
    result["checks"]["trace_error_shape"] = {
        "status_code": missing_trace.status_code,
        "ok": missing_trace.status_code == 404
        and missing_trace_payload.get("success") is False
        and missing_trace_payload.get("error", {}).get("code") == "trace_not_found",
        "error_code": missing_trace_payload.get("error", {}).get("code"),
    }

    ok = all(check.get("ok") for check in result["checks"].values())
    result["overall_ok"] = ok
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run())
