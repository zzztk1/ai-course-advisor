from __future__ import annotations

import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path


COMMON_CONFUSIONS = [
    ("咨询", "自询"),
    ("微信", "问信"),
    ("试听", "识听"),
    ("收费标准", "受费标准"),
    ("课程建议", "课成建议"),
]

NOISE_WHITE_CONFUSIONS = [
    ("专题提分班", "专题提分片"),
    ("先沟通", "实现沟通"),
    ("班型", "班行"),
    ("阅读", "月读"),
    ("作文", "做文"),
]

DEVICE_PHONE_CONFUSIONS = [
    ("联系方式", "练习方式"),
    ("函数", "韩述"),
    ("题型", "提醒"),
    ("补基础", "不基础"),
]

ACCENT_LIAONING_CONFUSIONS = [
    ("函数", "寒数"),
    ("什么课", "什么班行"),
    ("课程", "课成"),
    ("作业", "昨夜"),
]

PROFILE_CONFUSIONS = {
    "clean_standard": COMMON_CONFUSIONS,
    "noise_white": COMMON_CONFUSIONS + NOISE_WHITE_CONFUSIONS,
    "device_phone": COMMON_CONFUSIONS + DEVICE_PHONE_CONFUSIONS,
    "accent_liaoning": COMMON_CONFUSIONS + ACCENT_LIAONING_CONFUSIONS,
}

INTENT_BY_RETRIEVAL_CATEGORY = {
    "course_recommendation": "course_consult",
    "sprint_course": "course_consult",
    "pricing": "price_quote",
    "small_class": "price_quote",
    "course_cycle": "course_consult",
    "course_type": "course_consult",
    "lead_capture_logic": "trial_diagnosis",
}

TOP_K_CANDIDATES = [1, 2, 3, 4]


def _apply_simulated_confusions(text: str, audio_profile: str) -> tuple[str, list[str]]:
    noisy_text = text
    applied: list[str] = []
    for target, source in PROFILE_CONFUSIONS.get(audio_profile, COMMON_CONFUSIONS):
        if target in noisy_text:
            noisy_text = noisy_text.replace(target, source, 1)
            applied.append(f"{target}->{source}")
        if len(applied) >= 2:
            break
    return noisy_text, applied


def _keyword_hit(text: str, expected_keywords: list[str]) -> bool:
    return all(keyword in text for keyword in expected_keywords)


def _evaluate_mode(service, cases: list[dict], mode: str) -> dict[str, object]:
    results_by_top_k: dict[int, list[dict[str, object]]] = defaultdict(list)

    for case in cases:
        for top_k in TOP_K_CANDIDATES:
            started_at = time.perf_counter()
            retrieved_documents, kb_hit, filters = service.retrieve(
                query=case["query"],
                top_k=top_k,
                dense_weight_override=None if mode == "voice" else 0.8,
                intent=case["intent"],
                input_mode=mode,
            )
            elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
            combined_text = "\n".join(item["content"] for item in retrieved_documents)
            selected_docs = service._select_generation_documents(case["intent"], retrieved_documents)  # noqa: SLF001
            selected_chars = sum(len(item["content"]) for item in selected_docs)

            results_by_top_k[top_k].append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "audio_profile": case.get("audio_profile"),
                    "query": case["query"],
                    "expected_keywords": case["expected_keywords"],
                    "kb_hit": kb_hit,
                    "keyword_hit": _keyword_hit(combined_text, case["expected_keywords"]),
                    "elapsed_ms": elapsed_ms,
                    "selected_doc_count": len(selected_docs),
                    "selected_chars": selected_chars,
                    "dense_weight": filters.get("hybrid_dense_weight"),
                }
            )

    summary: list[dict[str, object]] = []
    for top_k in TOP_K_CANDIDATES:
        rows = results_by_top_k[top_k]
        summary.append(
            {
                "top_k": top_k,
                "total_cases": len(rows),
                "keyword_hit_rate": round(
                    sum(1 for row in rows if row["keyword_hit"]) / len(rows) * 100 if rows else 0.0,
                    2,
                ),
                "avg_elapsed_ms": round(
                    statistics.mean(float(row["elapsed_ms"]) for row in rows),
                    2,
                )
                if rows
                else 0.0,
                "avg_selected_doc_count": round(
                    statistics.mean(float(row["selected_doc_count"]) for row in rows),
                    2,
                )
                if rows
                else 0.0,
                "avg_selected_chars": round(
                    statistics.mean(float(row["selected_chars"]) for row in rows),
                    2,
                )
                if rows
                else 0.0,
            }
        )

    return {
        "mode": mode,
        "summary": summary,
        "results": {str(top_k): rows for top_k, rows in results_by_top_k.items()},
    }


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.app.rag import RAGService  # pylint: disable=import-error

    service = RAGService()
    base_cases = json.loads((project_root / "eval" / "retrieval_eval_cases.json").read_text(encoding="utf-8-sig"))

    text_cases: list[dict[str, object]] = []
    voice_cases: list[dict[str, object]] = []
    for base_case in base_cases:
        intent = INTENT_BY_RETRIEVAL_CATEGORY.get(base_case["category"], "course_consult")
        text_cases.append(
            {
                "id": base_case["id"],
                "category": base_case["category"],
                "query": base_case["query"],
                "intent": intent,
                "expected_keywords": base_case["expected_keywords"],
            }
        )
        for audio_profile in PROFILE_CONFUSIONS:
            simulated_query, applied_confusions = _apply_simulated_confusions(base_case["query"], audio_profile)
            voice_cases.append(
                {
                    "id": f"{base_case['id']}_{audio_profile}",
                    "category": base_case["category"],
                    "audio_profile": audio_profile,
                    "query": simulated_query,
                    "intent": intent,
                    "expected_keywords": base_case["expected_keywords"],
                    "applied_confusions": applied_confusions,
                }
            )

    text_eval = _evaluate_mode(service, text_cases, "text")
    voice_eval = _evaluate_mode(service, voice_cases, "voice")

    output = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "datasets": {
            "text": "retrieval_eval_cases.json",
            "voice": "retrieval_eval_cases.json x 4 audio profiles",
        },
        "text": text_eval,
        "voice": voice_eval,
    }

    output_path = project_root / "benchmarks" / f"top_k_eval_{datetime.now():%Y-%m-%d}.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"\nSaved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
