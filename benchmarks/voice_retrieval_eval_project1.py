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
    ("专题提分班", "专题提分版"),
    ("先沟通", "实现沟通"),
    ("课型", "班行"),
    ("阅读", "月读"),
    ("作文", "做文"),
]

DEVICE_PHONE_CONFUSIONS = [
    ("联系我", "练习我"),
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


def _keyword_coverage(combined_text: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 0.0
    matched = sum(1 for keyword in expected_keywords if keyword in combined_text)
    return round(matched / len(expected_keywords) * 100, 2)


def _summarize_by_group(results: list[dict[str, object]], field: str) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in results:
        grouped[str(item[field])].append(item)

    summary: list[dict[str, object]] = []
    for key, items in sorted(grouped.items(), key=lambda pair: pair[0]):
        summary.append(
            {
                field: key,
                "total_cases": len(items),
                "baseline_keyword_hit_rate": round(
                    sum(1 for item in items if item["baseline_keyword_hit"]) / len(items) * 100,
                    2,
                ),
                "optimized_keyword_hit_rate": round(
                    sum(1 for item in items if item["optimized_keyword_hit"]) / len(items) * 100,
                    2,
                ),
                "baseline_avg_coverage": round(
                    statistics.mean(float(item["baseline_keyword_coverage"]) for item in items),
                    2,
                ),
                "optimized_avg_coverage": round(
                    statistics.mean(float(item["optimized_keyword_coverage"]) for item in items),
                    2,
                ),
                "baseline_avg_elapsed_ms": round(
                    statistics.mean(float(item["baseline_elapsed_ms"]) for item in items),
                    2,
                ),
                "optimized_avg_elapsed_ms": round(
                    statistics.mean(float(item["optimized_elapsed_ms"]) for item in items),
                    2,
                ),
            }
        )
    return summary


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.app.rag import RAGService  # pylint: disable=import-error

    service = RAGService()
    base_cases = json.loads((project_root / "eval" / "retrieval_eval_cases.json").read_text(encoding="utf-8-sig"))

    results: list[dict[str, object]] = []
    baseline_elapsed_values: list[float] = []
    optimized_elapsed_values: list[float] = []

    for base_case in base_cases:
        for audio_profile in PROFILE_CONFUSIONS:
            simulated_query, applied_confusions = _apply_simulated_confusions(
                text=base_case["query"],
                audio_profile=audio_profile,
            )
            intent = INTENT_BY_RETRIEVAL_CATEGORY.get(base_case["category"], "course_consult")

            baseline_started_at = time.perf_counter()
            baseline_documents, baseline_kb_hit, baseline_filters = service.retrieve(
                query=simulated_query,
                dense_weight_override=0.8,
                intent=intent,
                input_mode="text",
            )
            baseline_elapsed_ms = round((time.perf_counter() - baseline_started_at) * 1000, 2)
            baseline_text = "\n".join(document["content"] for document in baseline_documents)
            baseline_keyword_hit = all(keyword in baseline_text for keyword in base_case["expected_keywords"])
            baseline_keyword_coverage = _keyword_coverage(baseline_text, base_case["expected_keywords"])

            optimized_started_at = time.perf_counter()
            optimized_documents, optimized_kb_hit, optimized_filters = service.retrieve(
                query=simulated_query,
                dense_weight_override=None,
                intent=intent,
                input_mode="voice",
            )
            optimized_elapsed_ms = round((time.perf_counter() - optimized_started_at) * 1000, 2)
            optimized_text = "\n".join(document["content"] for document in optimized_documents)
            optimized_keyword_hit = all(keyword in optimized_text for keyword in base_case["expected_keywords"])
            optimized_keyword_coverage = _keyword_coverage(optimized_text, base_case["expected_keywords"])

            baseline_elapsed_values.append(baseline_elapsed_ms)
            optimized_elapsed_values.append(optimized_elapsed_ms)

            results.append(
                {
                    "id": f"{base_case['id']}_{audio_profile}",
                    "base_case_id": base_case["id"],
                    "category": base_case["category"],
                    "audio_profile": audio_profile,
                    "expected_intent": intent,
                    "expected_keywords": base_case["expected_keywords"],
                    "simulated_query": simulated_query,
                    "applied_confusions": applied_confusions,
                    "baseline_keyword_hit": baseline_keyword_hit,
                    "optimized_keyword_hit": optimized_keyword_hit,
                    "baseline_keyword_coverage": baseline_keyword_coverage,
                    "optimized_keyword_coverage": optimized_keyword_coverage,
                    "baseline_elapsed_ms": baseline_elapsed_ms,
                    "optimized_elapsed_ms": optimized_elapsed_ms,
                    "baseline_kb_hit": baseline_kb_hit,
                    "optimized_kb_hit": optimized_kb_hit,
                    "baseline_dense_weight": baseline_filters.get("hybrid_dense_weight"),
                    "optimized_dense_weight": optimized_filters.get("hybrid_dense_weight"),
                    "baseline_candidate_k": baseline_filters.get("retrieval_candidate_k"),
                    "optimized_candidate_k": optimized_filters.get("retrieval_candidate_k"),
                    "baseline_top_k": baseline_filters.get("retrieval_top_k"),
                    "optimized_top_k": optimized_filters.get("retrieval_top_k"),
                    "baseline_top_result_preview": baseline_documents[0]["content"][:120] if baseline_documents else "",
                    "optimized_top_result_preview": optimized_documents[0]["content"][:120] if optimized_documents else "",
                }
            )

    total_cases = len(results)
    baseline_keyword_hits = sum(1 for item in results if item["baseline_keyword_hit"])
    optimized_keyword_hits = sum(1 for item in results if item["optimized_keyword_hit"])

    baseline_avg_elapsed = round(statistics.mean(baseline_elapsed_values), 2) if baseline_elapsed_values else 0.0
    optimized_avg_elapsed = round(statistics.mean(optimized_elapsed_values), 2) if optimized_elapsed_values else 0.0

    output = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "dataset": "retrieval_eval_cases.json x 4 audio profiles (simulated voice retrieval queries)",
        "total_cases": total_cases,
        "baseline": {
            "mode": "text_retrieval_plan",
            "dense_weight": 0.8,
            "keyword_hit_rate": round((baseline_keyword_hits / total_cases * 100) if total_cases else 0.0, 2),
            "avg_keyword_coverage": round(
                statistics.mean(float(item["baseline_keyword_coverage"]) for item in results),
                2,
            )
            if results
            else 0.0,
            "avg_elapsed_ms": baseline_avg_elapsed,
        },
        "optimized": {
            "mode": "voice_retrieval_plan",
            "keyword_hit_rate": round((optimized_keyword_hits / total_cases * 100) if total_cases else 0.0, 2),
            "avg_keyword_coverage": round(
                statistics.mean(float(item["optimized_keyword_coverage"]) for item in results),
                2,
            )
            if results
            else 0.0,
            "avg_elapsed_ms": optimized_avg_elapsed,
        },
        "delta": {
            "keyword_hit_rate": round(
                ((optimized_keyword_hits - baseline_keyword_hits) / total_cases * 100) if total_cases else 0.0,
                2,
            ),
            "avg_keyword_coverage": round(
                statistics.mean(float(item["optimized_keyword_coverage"]) for item in results)
                - statistics.mean(float(item["baseline_keyword_coverage"]) for item in results),
                2,
            )
            if results
            else 0.0,
            "avg_elapsed_ms": round(optimized_avg_elapsed - baseline_avg_elapsed, 2),
            "avg_elapsed_improvement_rate": round(
                ((baseline_avg_elapsed - optimized_avg_elapsed) / baseline_avg_elapsed * 100)
                if baseline_avg_elapsed
                else 0.0,
                2,
            ),
        },
        "category_summary": _summarize_by_group(results, "category"),
        "audio_profile_summary": _summarize_by_group(results, "audio_profile"),
        "badcases_preview": [
            item
            for item in results
            if item["optimized_keyword_hit"] is False or item["optimized_keyword_coverage"] < 100.0
        ][:20],
        "results": results,
    }

    output_path = project_root / "benchmarks" / "voice_retrieval_eval_2026-04-08.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
