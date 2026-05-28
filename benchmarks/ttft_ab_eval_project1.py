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
        "id": "ttft-ab-001",
        "message": "孩子数学基础一般，但最近状态有点焦虑，第一轮沟通建议怎么说？",
        "intent": "course_consult",
    },
    {
        "id": "ttft-ab-002",
        "message": "家长在一对一和小班之间犹豫时，应该怎么帮助他做选择？",
        "intent": "course_consult",
    },
    {
        "id": "ttft-ab-003",
        "message": "如果孩子同时想补英语写作和数学，第一轮应该怎么给建议更合适？",
        "intent": "course_consult",
    },
]

STRATEGIES = [
    {
        "name": "baseline_0_35_220",
        "temperature": 0.35,
        "max_tokens": 220,
    },
    {
        "name": "optimized_runtime",
        "temperature": None,
        "max_tokens": None,
    },
]


def _summarize_runs(name: str, runs: list[dict[str, object]]) -> dict[str, object]:
    ttft_values = [float(item["ttft_ms"]) for item in runs]
    total_values = [float(item["total_completion_ms"]) for item in runs]
    return {
        "strategy": name,
        "avg_ttft_ms": round(statistics.mean(ttft_values), 2),
        "p50_ttft_ms": round(statistics.median(ttft_values), 2),
        "avg_total_completion_ms": round(statistics.mean(total_values), 2),
        "runs": runs,
    }


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env", override=True)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.app.rag import RAGService  # pylint: disable=import-error

    service = RAGService()
    system_prompt, actual_variant, _ = service._build_system_prompt(  # pylint: disable=protected-access
        model_variant="aligned"
    )

    strategy_runs: dict[str, list[dict[str, object]]] = {item["name"]: [] for item in STRATEGIES}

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

        for strategy in STRATEGIES:
            temperature = strategy["temperature"]
            max_tokens = strategy["max_tokens"]
            if temperature is None:
                temperature = service._resolve_generation_temperature(case["intent"])  # pylint: disable=protected-access
            if max_tokens is None:
                max_tokens = service._resolve_generation_max_tokens(case["intent"])  # pylint: disable=protected-access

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
            strategy_runs[strategy["name"]].append(
                {
                    "case_id": case["id"],
                    "kb_hit": kb_hit,
                    "model_variant": actual_variant,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "ttft_ms": first_token_ms or total_ms,
                    "total_completion_ms": total_ms,
                    "answer_preview": "".join(output_parts)[:100],
                }
            )
            time.sleep(0.5)

    baseline = _summarize_runs("baseline_0_35_220", strategy_runs["baseline_0_35_220"])
    optimized = _summarize_runs("optimized_runtime", strategy_runs["optimized_runtime"])
    output = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "model_variant": actual_variant,
        "comparison": [baseline, optimized],
        "delta": {
            "avg_ttft_ms": round(
                float(optimized["avg_ttft_ms"]) - float(baseline["avg_ttft_ms"]),
                2,
            ),
            "avg_total_completion_ms": round(
                float(optimized["avg_total_completion_ms"]) - float(baseline["avg_total_completion_ms"]),
                2,
            ),
        },
    }

    output_path = project_root / "benchmarks" / "ttft_ab_eval_2026-04-08.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
