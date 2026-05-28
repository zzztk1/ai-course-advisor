"""
意图识别：规则优先 + 可选 LLM JSON 分类。
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from .escalation_intent import COMPLAINT_TERMS, POLICY_TERMS

INTENTS: tuple[str, ...] = (
    "course_consult",
    "price_quote",
    "trial_diagnosis",
    "schedule_teacher",
    "policy_contract",
    "complaint",
    "human_or_contact",
    "chitchat",
    "other",
)

RAG_INTENTS: frozenset[str] = frozenset(
    {
        "course_consult",
        "price_quote",
        "trial_diagnosis",
        "schedule_teacher",
        "other",
    }
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _last_user_line(history_text: str) -> str:
    if not history_text or not str(history_text).strip():
        return ""
    for line in reversed(history_text.strip().split("\n")):
        if line.startswith("家长:") or line.startswith("用户:"):
            return line.split(":", 1)[-1].strip()[:200]
    return ""


def classify_with_rules(text: str) -> str | None:
    if not text or not str(text).strip():
        return None
    normalized = str(text).strip()

    if any(keyword in normalized for keyword in COMPLAINT_TERMS):
        return "complaint"
    if any(keyword in normalized for keyword in POLICY_TERMS):
        return "policy_contract"

    human_keywords = (
        "转人工",
        "人工客服",
        "真人客服",
        "真人老师",
        "找客服",
        "联系你们",
        "怎么联系",
        "联系方式",
        "客服电话",
        "咨询电话",
        "官方电话",
        "微信多少",
        "微信号多少",
        "加你们",
        "加我微信",
        "联系我",
    )
    if any(keyword in normalized for keyword in human_keywords):
        return "human_or_contact"

    price_keywords = (
        "多少钱",
        "怎么收费",
        "收费标准",
        "课时费",
        "价位",
        "价格",
        "费用",
        "一小时",
        "多少钱一节",
        "学费",
        "贵不贵",
    )
    if any(keyword in normalized for keyword in price_keywords):
        return "price_quote"

    trial_keywords = ("试听", "试课", "测评", "诊断", "摸底")
    if any(keyword in normalized for keyword in trial_keywords):
        return "trial_diagnosis"

    schedule_keywords = (
        "排课",
        "上课时间",
        "换老师",
        "哪个老师",
        "老师安排",
        "课表",
        "档期",
        "固定老师",
        "固定同一个老师",
        "同一个老师",
    )
    if any(keyword in normalized for keyword in schedule_keywords):
        return "schedule_teacher"

    if len(normalized) <= 16:
        greeting_re = re.compile(
            r"^(你好|在吗|在么|嗨|哈喽|早上好|晚上好|中午好|谢谢|好的|好的谢谢|多谢|收到谢谢|嗯嗯|嗯|再见|拜拜)[。!！…~\s]*$",
            re.UNICODE,
        )
        if greeting_re.match(normalized):
            return "chitchat"

    course_keywords = (
        "选课",
        "报课",
        "报名",
        "初中",
        "高中",
        "年级",
        "科目",
        "薄弱",
        "补习",
        "辅导",
        "推荐",
        "怎么选",
        "适合",
        "数学",
        "英语",
        "语文",
        "物理",
        "化学",
        "生物",
        "课程",
    )
    if any(keyword in normalized for keyword in course_keywords):
        return "course_consult"

    return None


def _parse_llm_intent_json(raw: str) -> str | None:
    text = (raw or "").strip()
    if not text:
        return None
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if match:
            text = match.group(1).strip()
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            intent = payload.get("intent")
            if isinstance(intent, str) and intent in INTENTS:
                return intent
    except json.JSONDecodeError:
        pass
    match = re.search(r'"intent"\s*:\s*"([a-z_]+)"', text)
    if match and match.group(1) in INTENTS:
        return match.group(1)
    return None


def classify_with_llm(client: Any, model: str, text: str, history_snippet: str) -> str:
    system_prompt = (
        "你是意图分类器。只输出一行合法 JSON，不要 markdown，不要解释。"
        '格式：{"intent":"<intent_id>","confidence":0.0}。'
        f"<intent_id> 必须是以下之一：{','.join(INTENTS)}。"
        "course_consult=课程咨询；price_quote=价格收费；trial_diagnosis=试听测评；"
        "schedule_teacher=排课老师时间；policy_contract=合同退费协议；complaint=投诉不满；"
        "human_or_contact=转人工或联系方式；chitchat=寒暄；other=无法归类。"
    )
    user_content = f"用户原话：{text.strip()[:500]}\n"
    if history_snippet:
        user_content += f"上一轮用户：{history_snippet[:200]}\n"
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.1,
            max_tokens=64,
        )
        raw = (response.choices[0].message.content or "").strip()
        parsed = _parse_llm_intent_json(raw)
        if parsed:
            return parsed
    except Exception:
        pass
    return "other"


def resolve_intent(
    text: str,
    history_text: str,
    client: Any | None,
    model: str | None,
) -> str:
    if not _env_bool("INTENT_ENABLED", True):
        return "course_consult"
    matched = classify_with_rules(text)
    if matched:
        return matched
    if _env_bool("INTENT_USE_LLM", False) and client is not None and model:
        return classify_with_llm(client, model, text, _last_user_line(history_text))
    return "course_consult"


def build_human_or_contact_reply(has_contact: bool) -> str:
    lines = [
        "您好，如需教务或课程顾问进一步沟通，您可以直接留下手机号或微信号。",
        "也欢迎同时告诉我孩子的年级、科目和当前目标，我可以先帮您做基础选课建议。",
    ]
    if has_contact:
        lines.append("我们已经尝试识别您当前消息里的联系方式，后续沟通会更方便。")
    return "\n".join(lines)


def build_chitchat_reply() -> str:
    return (
        "您好，我是学道家教的 AI 选课顾问。"
        "您可以直接告诉我孩子的年级、科目、薄弱点或提分目标，我会给出更有针对性的建议。"
    )
