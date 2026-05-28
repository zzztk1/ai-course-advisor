from __future__ import annotations

import re

POLICY_TERMS = (
    "合同",
    "协议",
    "退费",
    "退款",
    "细则",
    "条款",
    "书面",
    "违约金",
    "霸王条款",
    "解除合同",
    "解除协议",
)

COMPLAINT_TERMS = (
    "投诉",
    "不满",
    "差评",
    "举报",
    "欺骗",
    "虚假宣传",
)

PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
WECHAT_RE = re.compile(r"(?:微信|vx|VX|微信号)[:：\s]*([a-zA-Z0-9_\-]{4,})")


def match_escalation(text: str) -> str | None:
    if not text or not str(text).strip():
        return None
    normalized = str(text).strip()
    hit_policy = any(term in normalized for term in POLICY_TERMS)
    hit_complaint = any(term in normalized for term in COMPLAINT_TERMS)
    if hit_complaint:
        return "complaint"
    if hit_policy:
        return "policy"
    return None


def extract_contact_summary(text: str) -> str:
    if not text:
        return ""
    normalized = str(text).strip()
    parts: list[str] = []
    for match in PHONE_RE.finditer(normalized):
        parts.append(f"手机:{match.group(0)}")
    for match in EMAIL_RE.finditer(normalized):
        parts.append(f"邮箱:{match.group(0)}")
    wechat_match = WECHAT_RE.search(normalized)
    if wechat_match:
        parts.append(f"微信:{wechat_match.group(1)}")
    return "；".join(parts)


def user_message_has_substance(text: str) -> bool:
    normalized = (text or "").strip()
    if len(normalized) < 12:
        return False
    if extract_contact_summary(normalized) and len(normalized) < 30:
        return False
    return True


def build_escalation_reply(*, kind: str, has_contact: bool, user_gave_detail: bool) -> str:
    label = "投诉或退费诉求" if kind == "complaint" else "合同、退费或协议相关咨询"
    lines = [
        f"您好，您提到的内容属于{label}，需要由教务或客服专人进一步核对处理。",
        "在线顾问不能代替书面约定，也不能直接给出最终处理结论。",
    ]
    if user_gave_detail:
        lines.append("我们已经收到您当前提供的情况说明，后续会一并转交专人查看。")
    lines.extend(
        [
            "请补充关键信息：事由、学员年级、报名或缴费的大致时间。",
            "也请留下手机号或微信号，方便专人在工作时间内与您联系。",
            "提交后会有专人继续跟进，请保持通讯畅通。",
        ]
    )
    if has_contact:
        lines.append("我们已经识别到您消息中的联系方式，后续沟通会更顺畅。")
    return "\n".join(lines)
