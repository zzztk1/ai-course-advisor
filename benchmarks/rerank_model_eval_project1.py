from __future__ import annotations

import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from sentence_transformers import CrossEncoder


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

RERANK_MODELS = [
    "maidalun1020/bce-reranker-base_v1",
    "BAAI/bge-reranker-base",
    "BAAI/bge-reranker-v2-m3",
]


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


def _build_candidates(service, query: str, intent: str) -> tuple[list[dict], dict, float]:
    retrieval_started_at = time.perf_counter()
    retrieval_plan = service._resolve_retrieval_plan(  # noqa: SLF001
        query=query,
        intent=intent,
        input_mode="voice",
        top_k=None,
        dense_weight_override=None,
    )
    normalized_query = str(retrieval_plan["normalized_query"])
    candidate_k = int(retrieval_plan["candidate_k"])
    resolved_top_k = int(retrieval_plan["top_k"])
    dense_weight = float(retrieval_plan["dense_weight"])
    priority_terms = list(retrieval_plan["priority_terms"])

    query_filters = service._infer_query_filters(normalized_query)  # noqa: SLF001
    where = service._build_where_clause(query_filters)  # noqa: SLF001

    def _run_query(active_where: dict | None):
        return service.collection.query(
            query_texts=[normalized_query],
            n_results=min(candidate_k, service.collection.count()),
            where=active_where,
        )

    filter_relaxed = False
    try:
        results = _run_query(where)
        documents = results["documents"][0] if results["documents"] else []
        if where and not documents:
            results = _run_query(None)
            filter_relaxed = True
    except Exception:
        results = _run_query(None)
        filter_relaxed = bool(where)

    documents = results["documents"][0] if results["documents"] else []
    distances = results["distances"][0] if results["distances"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []

    retrieval_documents: list[dict] = []
    for index, content in enumerate(documents):
        retrieval_documents.append(
            {
                "rank": index + 1,
                "content": content,
                "distance": float(distances[index]) if index < len(distances) else None,
                "metadata": metadatas[index] if index < len(metadatas) and metadatas[index] else {},
            }
        )

    baseline_documents = service._apply_hybrid_rerank(  # noqa: SLF001
        query=normalized_query,
        retrieved_documents=retrieval_documents,
        dense_weight=dense_weight,
        input_mode="voice",
        priority_terms=priority_terms,
    )[:resolved_top_k]

    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started_at) * 1000, 2)
    filters = {
        "normalized_query": normalized_query,
        "retrieval_candidate_k": candidate_k,
        "retrieval_top_k": resolved_top_k,
        "hybrid_dense_weight": dense_weight,
        "priority_terms": priority_terms,
        "metadata_filter": query_filters,
        "filter_relaxed": filter_relaxed,
    }
    return baseline_documents, filters, retrieval_elapsed_ms


def _rerank_documents(model: CrossEncoder, query: str, documents: list[dict]) -> tuple[list[dict], float]:
    if not documents:
        return [], 0.0
    rerank_started_at = time.perf_counter()
    pairs = [[query, item["content"]] for item in documents]
    scores = model.predict(pairs, convert_to_numpy=True, show_progress_bar=False)
    reranked = []
    for item, score in zip(documents, scores, strict=True):
        reranked.append({**item, "rerank_score": float(score)})
    reranked.sort(
        key=lambda item: (
            -float(item["rerank_score"]),
            float(item.get("distance") if item.get("distance") is not None else 999999.0),
            item["content"],
        )
    )
    for index, item in enumerate(reranked, start=1):
        item["rank"] = index
    rerank_elapsed_ms = round((time.perf_counter() - rerank_started_at) * 1000, 2)
    return reranked, rerank_elapsed_ms


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.app.rag import RAGService  # pylint: disable=import-error

    service = RAGService()
    base_cases = json.loads((project_root / "eval" / "retrieval_eval_cases.json").read_text(encoding="utf-8-sig"))

    benchmark_rows: list[dict[str, object]] = []
    baseline_elapsed_values: list[float] = []
    baseline_top1_hits = 0

    for base_case in base_cases:
        for audio_profile in PROFILE_CONFUSIONS:
            simulated_query, applied_confusions = _apply_simulated_confusions(
                text=base_case["query"],
                audio_profile=audio_profile,
            )
            intent = INTENT_BY_RETRIEVAL_CATEGORY.get(base_case["category"], "course_consult")
            baseline_documents, filters, baseline_elapsed_ms = _build_candidates(
                service=service,
                query=simulated_query,
                intent=intent,
            )
            baseline_top1_text = baseline_documents[0]["content"] if baseline_documents else ""
            baseline_top1_hit = _keyword_hit(baseline_top1_text, base_case["expected_keywords"])
            if baseline_top1_hit:
                baseline_top1_hits += 1
            baseline_elapsed_values.append(baseline_elapsed_ms)
            benchmark_rows.append(
                {
                    "id": f"{base_case['id']}_{audio_profile}",
                    "base_case_id": base_case["id"],
                    "category": base_case["category"],
                    "audio_profile": audio_profile,
                    "intent": intent,
                    "query": simulated_query,
                    "applied_confusions": applied_confusions,
                    "expected_keywords": base_case["expected_keywords"],
                    "filters": filters,
                    "baseline_elapsed_ms": baseline_elapsed_ms,
                    "baseline_top1_hit": baseline_top1_hit,
                    "baseline_top1_preview": baseline_top1_text[:120],
                    "baseline_candidates": baseline_documents,
                }
            )

    total_cases = len(benchmark_rows)
    baseline_avg_elapsed_ms = round(statistics.mean(baseline_elapsed_values), 2) if baseline_elapsed_values else 0.0

    model_summaries: list[dict[str, object]] = []
    for model_name in RERANK_MODELS:
        encoder = CrossEncoder(model_name, trust_remote_code=False)
        rerank_elapsed_values: list[float] = []
        end_to_end_elapsed_values: list[float] = []
        rerank_top1_hits = 0
        badcases: list[dict[str, object]] = []
        category_buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
        profile_buckets: dict[str, list[dict[str, object]]] = defaultdict(list)

        for row in benchmark_rows:
            reranked, rerank_elapsed_ms = _rerank_documents(
                model=encoder,
                query=str(row["query"]),
                documents=list(row["baseline_candidates"]),
            )
            rerank_top1_text = reranked[0]["content"] if reranked else ""
            rerank_top1_hit = _keyword_hit(rerank_top1_text, list(row["expected_keywords"]))
            if rerank_top1_hit:
                rerank_top1_hits += 1

            rerank_elapsed_values.append(rerank_elapsed_ms)
            end_to_end_elapsed_values.append(float(row["baseline_elapsed_ms"]) + rerank_elapsed_ms)

            detail = {
                "id": row["id"],
                "category": row["category"],
                "audio_profile": row["audio_profile"],
                "baseline_top1_hit": row["baseline_top1_hit"],
                "rerank_top1_hit": rerank_top1_hit,
                "baseline_elapsed_ms": row["baseline_elapsed_ms"],
                "rerank_elapsed_ms": rerank_elapsed_ms,
                "end_to_end_elapsed_ms": round(float(row["baseline_elapsed_ms"]) + rerank_elapsed_ms, 2),
            }
            category_buckets[str(row["category"])].append(detail)
            profile_buckets[str(row["audio_profile"])].append(detail)
            if not rerank_top1_hit:
                badcases.append(
                    {
                        **detail,
                        "query": row["query"],
                        "expected_keywords": row["expected_keywords"],
                        "baseline_top1_preview": row["baseline_top1_preview"],
                        "rerank_top1_preview": rerank_top1_text[:120],
                    }
                )

        def _summarize(grouped: dict[str, list[dict[str, object]]], field: str) -> list[dict[str, object]]:
            summary: list[dict[str, object]] = []
            for key, items in sorted(grouped.items(), key=lambda pair: pair[0]):
                summary.append(
                    {
                        field: key,
                        "total_cases": len(items),
                        "top1_hit_rate": round(
                            sum(1 for item in items if item["rerank_top1_hit"]) / len(items) * 100,
                            2,
                        ),
                        "avg_rerank_ms": round(
                            statistics.mean(float(item["rerank_elapsed_ms"]) for item in items),
                            2,
                        ),
                        "avg_end_to_end_ms": round(
                            statistics.mean(float(item["end_to_end_elapsed_ms"]) for item in items),
                            2,
                        ),
                    }
                )
            return summary

        model_summaries.append(
            {
                "model_name": model_name,
                "total_cases": total_cases,
                "top1_hit_rate": round((rerank_top1_hits / total_cases * 100) if total_cases else 0.0, 2),
                "avg_rerank_ms": round(statistics.mean(rerank_elapsed_values), 2) if rerank_elapsed_values else 0.0,
                "avg_end_to_end_ms": round(statistics.mean(end_to_end_elapsed_values), 2)
                if end_to_end_elapsed_values
                else 0.0,
                "vs_baseline_top1_delta": round(
                    ((rerank_top1_hits - baseline_top1_hits) / total_cases * 100) if total_cases else 0.0,
                    2,
                ),
                "vs_baseline_latency_delta_ms": round(
                    (
                        statistics.mean(end_to_end_elapsed_values) - baseline_avg_elapsed_ms
                        if end_to_end_elapsed_values
                        else 0.0
                    ),
                    2,
                ),
                "category_summary": _summarize(category_buckets, "category"),
                "audio_profile_summary": _summarize(profile_buckets, "audio_profile"),
                "badcases_preview": badcases[:20],
            }
        )

    output = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "dataset": "retrieval_eval_cases.json x 4 audio profiles (40 simulated voice retrieval queries)",
        "baseline": {
            "mode": "current_voice_retrieval_plan_without_real_rerank",
            "total_cases": total_cases,
            "top1_hit_rate": round((baseline_top1_hits / total_cases * 100) if total_cases else 0.0, 2),
            "avg_retrieval_elapsed_ms": baseline_avg_elapsed_ms,
        },
        "models": model_summaries,
    }

    output_path = project_root / "benchmarks" / f"rerank_model_eval_{datetime.now():%Y-%m-%d}.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"\nSaved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
