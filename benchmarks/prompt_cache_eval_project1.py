from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


def _usage_to_dict(response) -> dict[str, object]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "cached_tokens": getattr(usage, "cached_tokens", None),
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

    repeated_message = "孩子初二数学基础一般，想先了解同步巩固课程怎么安排。"
    repeated_documents, _, _ = service.retrieve(repeated_message, dense_weight_override=0.8)
    repeated_selected = service._select_generation_documents(  # pylint: disable=protected-access
        "course_consult",
        repeated_documents,
    )
    repeated_user_prompt = service._build_user_prompt(  # pylint: disable=protected-access
        repeated_message,
        "",
        repeated_selected,
    )

    repeated_runs: list[dict[str, object]] = []
    for round_index in range(1, 3):
        started_at = time.perf_counter()
        response = service.client.chat.completions.create(
            model=service.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": repeated_user_prompt},
            ],
            temperature=0.2,
            max_tokens=120,
        )
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        usage = _usage_to_dict(response)
        repeated_runs.append(
            {
                "round": round_index,
                "elapsed_ms": elapsed_ms,
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": usage.get("cached_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "answer_preview": response.choices[0].message.content[:100],
            }
        )
        time.sleep(1)

    conversation_turns = [
        {
            "turn": 1,
            "history_text": "",
            "message": "孩子初二数学基础一般，最近函数和几何都不太稳，先建议什么课程？",
        },
        {
            "turn": 2,
            "history_text": (
                "家长：孩子初二数学基础一般，最近函数和几何都不太稳，先建议什么课程？\n"
                "顾问：建议先从同步巩固开始，再根据函数和几何的薄弱点细化安排。"
            ),
            "message": "如果时间不多，函数和几何应该先抓哪一个？",
        },
    ]

    conversation_runs: list[dict[str, object]] = []
    for turn in conversation_turns:
        retrieved_documents, _, _ = service.retrieve(turn["message"], dense_weight_override=0.8)
        selected_documents = service._select_generation_documents(  # pylint: disable=protected-access
            "course_consult",
            retrieved_documents,
        )
        user_prompt = service._build_user_prompt(  # pylint: disable=protected-access
            turn["message"],
            turn["history_text"],
            selected_documents,
        )

        started_at = time.perf_counter()
        response = service.client.chat.completions.create(
            model=service.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=160,
        )
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        usage = _usage_to_dict(response)
        conversation_runs.append(
            {
                "turn": turn["turn"],
                "elapsed_ms": elapsed_ms,
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": usage.get("cached_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "answer_preview": response.choices[0].message.content[:100],
            }
        )
        time.sleep(1)

    output = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "model": service.model,
        "model_variant": actual_variant,
        "repeated_request_eval": repeated_runs,
        "multi_turn_eval": conversation_runs,
        "notes": [
            "StepFun official prompt cache signal is reflected in usage.cached_tokens.",
            "This benchmark checks both identical repeated requests and adjacent multi-turn requests.",
            "KV Cache is provider-side runtime behavior and is not directly measured here.",
        ],
    }

    output_path = project_root / "benchmarks" / "prompt_cache_eval_2026-04-08.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
