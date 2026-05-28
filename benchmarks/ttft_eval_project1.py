from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


CASES = [
    {
        "id": "ttft-001",
        "message": "孩子数学基础一般，但最近状态有点焦虑，第一轮沟通建议怎么说？",
        "intent": "course_consult",
    },
    {
        "id": "ttft-002",
        "message": "家长在一对一和小班之间犹豫时，应该怎么帮助他做选择？",
        "intent": "course_consult",
    },
    {
        "id": "ttft-003",
        "message": "如果孩子同时想补英语写作和数学，第一轮应该怎么给建议更合适？",
        "intent": "course_consult",
    },
]


def _load_json(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _load_fallback_metrics(project_root: Path) -> dict[str, object]:
    latency_path = project_root / "benchmarks" / "latency_eval_2026-04-08.json"
    voice_path = project_root / "benchmarks" / "voice_validation_2026-04-08.json"

    latency_data = _load_json(latency_path) or {}
    voice_data = _load_json(voice_path) or {}
    checks = voice_data.get("checks", {}) if isinstance(voice_data, dict) else {}
    api_voice = checks.get("api_voice_session", {}) if isinstance(checks, dict) else {}

    return {
        "text_api_avg_ms": (
            latency_data.get("api_elapsed_ms", {}).get("avg")
            if isinstance(latency_data.get("api_elapsed_ms"), dict)
            else None
        ),
        "text_api_p50_ms": (
            latency_data.get("api_elapsed_ms", {}).get("p50")
            if isinstance(latency_data.get("api_elapsed_ms"), dict)
            else None
        ),
        "voice_first_response_ms": (
            api_voice.get("response_time_ms")
            if isinstance(api_voice, dict)
            else None
        ),
    }


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env", override=True)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.app.rag import RAGService  # pylint: disable=import-error

    output_path = project_root / "benchmarks" / "ttft_eval_2026-04-08.json"
    fallback_metrics = _load_fallback_metrics(project_root)

    service = RAGService()
    rounds = 2
    case_results: list[dict[str, object]] = []
    ttft_values: list[float] = []
    total_values: list[float] = []
    blocker_reason: str | None = None
    actual_variant = "aligned"

    try:
        system_prompt, actual_variant, _ = service._build_system_prompt(  # pylint: disable=protected-access
            model_variant="aligned"
        )

        for case in CASES:
            retrieved_documents, kb_hit, _ = service.retrieve(case["message"], dense_weight_override=0.8)
            selected_documents = service._select_generation_documents(  # pylint: disable=protected-access
                case["intent"],
                retrieved_documents,
            )
            user_prompt = service._build_user_prompt(  # pylint: disable=protected-access
                user_question=case["message"],
                history_text="",
                retrieved_documents=selected_documents,
            )
            temperature = service._resolve_generation_temperature(case["intent"])  # pylint: disable=protected-access
            max_tokens = service._resolve_generation_max_tokens(case["intent"])  # pylint: disable=protected-access

            for round_index in range(1, rounds + 1):
                started_at = time.perf_counter()
                first_token_ms: float | None = None
                output_parts: list[str] = []

                stream = service.client.chat.completions.create(
                    model=service.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )

                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = getattr(chunk.choices[0].delta, "content", None)
                    if delta:
                        if first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - started_at) * 1000, 2)
                        output_parts.append(delta)

                total_ms = round((time.perf_counter() - started_at) * 1000, 2)
                first_token_ms = first_token_ms or total_ms

                ttft_values.append(first_token_ms)
                total_values.append(total_ms)
                case_results.append(
                    {
                        "id": case["id"],
                        "round": round_index,
                        "kb_hit": kb_hit,
                        "model_variant": actual_variant,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "ttft_ms": first_token_ms,
                        "total_completion_ms": total_ms,
                        "answer_preview": "".join(output_parts)[:120],
                    }
                )
    except Exception as error:  # pragma: no cover - benchmark fallback path
        blocker_reason = f"{type(error).__name__}: {error}"

    output = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "rounds_per_case": rounds,
        "model_variant": actual_variant,
        "stream_ttft_available": blocker_reason is None,
        "status": "ok" if blocker_reason is None else "blocked",
        "avg_ttft_ms": round(statistics.mean(ttft_values), 2) if ttft_values else None,
        "p50_ttft_ms": round(statistics.median(ttft_values), 2) if ttft_values else None,
        "avg_total_completion_ms": round(statistics.mean(total_values), 2) if total_values else None,
        "results": case_results,
        "blocker_reason": blocker_reason,
        "fallback_reference_metrics": fallback_metrics,
        "notes": [
            "This script measures provider streaming first-token latency for the aligned prompt.",
            "If the provider API key is invalid or unavailable, the script records a blocked state instead of failing hard.",
            "Fallback metrics reference current text API latency and voice first-response latency from local benchmark outputs.",
        ],
    }

    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
