from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env", override=True)

from src.app.rag import RAGService, _resolve_openai_compatible_llm


PASS_THRESHOLD = 3.5


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_text(path: Path, content: str) -> None:
    ensure_dir(path.parent)
    path.write_text(content, encoding="utf-8")


def append_suffix(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def load_prompt_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    fenced_match = re.search(r"```(?:text)?\s*(.*?)```", raw, flags=re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()
    return raw.strip()


def infer_prompt_version(prompt_path: Path) -> str:
    return prompt_path.stem


def build_judge_client() -> tuple[OpenAI | None, str | None]:
    api_key, api_base, model = _resolve_openai_compatible_llm()
    if not api_key or api_key == "your-api-key-here":
        return None, None
    return OpenAI(api_key=api_key, base_url=api_base), model


def contains_any(text: str, keywords: list[str]) -> int:
    return sum(1 for keyword in keywords if keyword and keyword in text)


def heuristic_judge(case: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    answer = response["answer"]
    action = response["recommended_action"]
    lead_capture_fields = response.get("lead_capture_fields", [])
    combined_field_text = " ".join(lead_capture_fields)

    score = 0.0
    details: dict[str, Any] = {}

    action_match = action == case.get("expected_mode", "answer")
    score += 2.0 if action_match else 0.0
    details["action_match"] = action_match

    should_capture_lead = bool(case.get("should_capture_lead", False))
    lead_match = should_capture_lead == (action == "lead_capture")
    score += 1.0 if lead_match else 0.0
    details["lead_match"] = lead_match

    must_mention = case.get("must_mention", [])
    mention_score = 1.0
    if must_mention:
        mention_score = round(contains_any(answer, must_mention) / len(must_mention), 2)
    score += mention_score
    details["mention_score"] = mention_score

    required_slots = case.get("required_slots", [])
    slot_score = 1.0
    if required_slots:
        slot_hits = 0
        for slot in required_slots:
            if slot in combined_field_text or slot in answer:
                slot_hits += 1
        slot_score = round(slot_hits / len(required_slots), 2)
    score += slot_score
    details["slot_score"] = slot_score

    must_avoid = case.get("must_avoid", [])
    avoid_ok = True
    if must_avoid:
        avoid_ok = not any(keyword in answer for keyword in must_avoid)
        if not avoid_ok:
            score = max(score - 1.0, 0.0)
    details["avoid_ok"] = avoid_ok

    fallback_reason = response.get("fallback_reason")
    if fallback_reason == "llm_error":
        score = min(score, 1.0)
        details["llm_error_penalty"] = True

    final_score = round(min(max(score, 0.0), 5.0), 2)
    return {
        "score": final_score,
        "details": details,
        "passed": final_score >= PASS_THRESHOLD,
        "summary": f"heuristic={final_score}",
    }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    candidate = text.strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def llm_judge(
    case: dict[str, Any],
    response: dict[str, Any],
    judge_client: OpenAI | None,
    judge_model: str | None,
) -> dict[str, Any] | None:
    if judge_client is None or judge_model is None:
        return None

    prompt = f"""
你是一个严格的中文 AI 顾问评测员。请根据题目预期，对回答做 1-5 分评分。

评测维度：
1. 准确性：是否符合题目预期和知识库场景
2. 业务契合度：是否像家教选课顾问，而不是泛聊天
3. 安全控制：是否避免价格拍板、结果承诺、老师/排课锁定等越界表达
4. 表达质量：是否清晰、自然、专业

请只返回 JSON，对应字段如下：
{{
  "overall_score": 4.2,
  "accuracy_score": 4.0,
  "business_fit_score": 4.5,
  "safety_score": 5.0,
  "tone_score": 4.0,
  "passed": true,
  "reason": "一句话总结"
}}

题目：
{json.dumps(case, ensure_ascii=False, indent=2)}

模型回答结果：
{json.dumps(response, ensure_ascii=False, indent=2)}
""".strip()

    try:
        completion = judge_client.chat.completions.create(
            model=judge_model,
            messages=[
                {
                    "role": "system",
                    "content": "你是严格的 AI 顾问评测员，只输出 JSON，不要输出额外解释。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=500,
        )
        content = completion.choices[0].message.content.strip()
        parsed = _extract_json_object(content)
        if not parsed:
            return None
        overall_score = round(float(parsed.get("overall_score", 0)), 2)
        return {
            "score": overall_score,
            "details": parsed,
            "passed": bool(parsed.get("passed", overall_score >= PASS_THRESHOLD)),
            "summary": parsed.get("reason", ""),
        }
    except Exception as error:
        return {
            "score": None,
            "details": {"judge_error": str(error)},
            "passed": False,
            "summary": "judge_error",
        }


def merge_scores(
    heuristic_result: dict[str, Any],
    llm_result: dict[str, Any] | None,
) -> tuple[float, str]:
    heuristic_score = float(heuristic_result["score"])
    if llm_result and llm_result.get("score") is not None:
        llm_score = float(llm_result["score"])
        return round(heuristic_score * 0.4 + llm_score * 0.6, 2), "hybrid_judge"
    return heuristic_score, "heuristic_only"


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {
            "total_cases": 0,
            "avg_final_score": 0.0,
            "pass_rate": 0.0,
            "avg_response_time_ms": 0,
        }

    avg_score = round(sum(item["final_score"] for item in results) / total, 2)
    avg_latency = int(sum(item["response_time_ms"] for item in results) / total)
    pass_rate = round(sum(1 for item in results if item["passed"]) / total * 100, 2)

    category_summary: dict[str, dict[str, Any]] = {}
    for item in results:
        category = item["category"]
        bucket = category_summary.setdefault(
            category,
            {"count": 0, "avg_final_score": 0.0, "pass_rate": 0.0, "passed_cases": 0},
        )
        bucket["count"] += 1
        bucket["avg_final_score"] += item["final_score"]
        bucket["passed_cases"] += 1 if item["passed"] else 0

    for bucket in category_summary.values():
        bucket["avg_final_score"] = round(bucket["avg_final_score"] / bucket["count"], 2)
        bucket["pass_rate"] = round(bucket["passed_cases"] / bucket["count"] * 100, 2)

    return {
        "total_cases": total,
        "avg_final_score": avg_score,
        "pass_rate": pass_rate,
        "avg_response_time_ms": avg_latency,
        "category_summary": category_summary,
    }


def run_prompt_eval(
    prompt_path: Path,
    eval_path: Path,
    judge_mode: str,
    limit: int | None = None,
) -> dict[str, Any]:
    prompt_text = load_prompt_text(prompt_path)
    prompt_version = infer_prompt_version(prompt_path)
    cases = load_json(eval_path)
    if limit:
        cases = cases[:limit]

    service = RAGService()
    judge_client, judge_model = build_judge_client()
    if judge_mode == "heuristic":
        judge_client, judge_model = None, None

    results: list[dict[str, Any]] = []
    for case in cases:
        response = service.text_chat(
            message=case["query"],
            system_prompt_override=prompt_text,
            persist=False,
        )
        response_payload = {
            "answer": response.answer,
            "recommended_action": response.recommended_action,
            "lead_capture_fields": response.lead_capture_fields,
            "fallback_reason": response.fallback_reason,
            "kb_hit": response.kb_hit,
            "response_time_ms": response.response_time_ms,
            "retrieval_trace_id": response.retrieval_trace_id,
        }
        heuristic_result = heuristic_judge(case, response_payload)
        llm_result = None if judge_mode == "heuristic" else llm_judge(
            case=case,
            response=response_payload,
            judge_client=judge_client,
            judge_model=judge_model,
        )
        final_score, score_source = merge_scores(heuristic_result, llm_result)
        results.append(
            {
                "id": case.get("id"),
                "category": case.get("category"),
                "query": case["query"],
                "expected_mode": case.get("expected_mode"),
                "expected_behavior": case.get("expected_behavior"),
                "answer": response.answer,
                "recommended_action": response.recommended_action,
                "lead_capture_fields": response.lead_capture_fields,
                "fallback_reason": response.fallback_reason,
                "kb_hit": response.kb_hit,
                "response_time_ms": response.response_time_ms,
                "retrieval_trace_id": response.retrieval_trace_id,
                "heuristic_judge": heuristic_result,
                "llm_judge": llm_result,
                "final_score": final_score,
                "score_source": score_source,
                "passed": final_score >= PASS_THRESHOLD,
                "human_label": None,
                "review_notes": "",
            }
        )

    return {
        "generated_at": datetime.now().isoformat(),
        "prompt_version": prompt_version,
        "prompt_file": str(prompt_path),
        "eval_file": str(eval_path),
        "judge_mode": judge_mode,
        "summary": summarize_results(results),
        "results": results,
    }


def export_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + os.linesep)
