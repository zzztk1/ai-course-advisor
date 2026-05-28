from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from uuid import uuid4

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

from .config import Settings, load_settings
from .demo_flows import resolve_demo_flow_reply
from .escalation_intent import build_escalation_reply, extract_contact_summary, user_message_has_substance
from .intent_router import RAG_INTENTS, build_chitchat_reply, build_human_or_contact_reply, resolve_intent
from .schemas import RetrievalDocument, TextChatResponse, VoiceSessionResponse
from .tracker import DataTracker
from .voice import VoiceHandler

PROMPT_FILE_BY_VARIANT = {
    "base": "project1_system_prompt_v0_base.md",
    "aligned": "project1_system_prompt_v1_aligned.md",
    "tuned": "project1_system_prompt_v2_tuned.md",
}

GRADE_KEYWORDS = ["初一", "初二", "初三", "高一", "高二", "高三"]
SUBJECT_KEYWORDS = ["数学", "英语", "语文", "物理", "化学", "生物"]
SCENARIO_KEYWORDS = ["试听", "诊断", "提分", "冲刺", "一对一", "小班", "寒假", "暑假"]
COURSE_TYPE_KEYWORDS = ["同步巩固", "专题提分", "考前冲刺", "拔高/竞赛", "写作/口语专项", "写作专项"]
WRITING_KEYWORDS = ["读后续写", "写作", "口语", "作文"]
CYCLE_QUERY_KEYWORDS = ["多久", "周期", "多长时间", "几周"]
LEAD_CAPTURE_KEYWORDS = ["微信", "电话", "联系方式", "联系我", "回访", "安排老师", "安排时间"]
INFO_COLLECTION_QUERY_KEYWORDS = ["哪些信息", "提供哪些信息", "先提供什么", "先问什么", "需要哪些信息"]
USER_CALLBACK_KEYWORDS = ["联系我", "回访", "电话联系", "加我微信", "加微信", "晚点电话", "详细聊"]
RESULT_COMMITMENT_KEYWORDS = ["一定能", "保分", "保证提", "保证上", "结果保证", "全额退"]
PRICING_COMMITMENT_KEYWORDS = ["最低价", "优惠", "拍板", "直接定", "便宜点"]
SCHEDULE_COMMITMENT_KEYWORDS = ["指定", "固定上课", "锁定", "安排老师", "安排时间", "下周二", "名师"]
COURSE_CYCLE_BY_TYPE = {
    "同步巩固": "建议先按4到8周安排",
    "专题提分": "建议先按2到4周安排",
    "考前冲刺": "建议先按3到6周安排",
    "拔高/竞赛": "建议先按4到8周安排",
    "写作/口语专项": "建议先按2到4周安排",
}
VOICE_RETRIEVAL_REPLACEMENTS = {
    "词询": "咨询",
    "词寻": "咨询",
    "资讯": "咨询",
    "词会": "词汇",
    "受费标准": "收费标准",
    "课成建议": "课程建议",
    "专题提分版": "专题提分班",
    "实现沟通": "先沟通",
    "周七": "周期",
    "更何事": "更合适",
    "课程商": "课程上",
    "骗弱": "偏弱",
    "寒数": "函数",
    "初学": "数学",
    "月读": "阅读",
    "越读": "阅读",
    "实验体": "实验题",
    "做文": "作文",
    "一颗": "一科",
    "机想": "既想",
    "再家英语写作": "再加英语写作",
    "取设": "取舍",
    "不记处": "补基础",
    "更闻一点": "更稳一点",
    "往上后": "晚饭后",
    "连续我": "联系我",
    "去见": "区间",
    "词会薄弱": "词汇薄弱",
    "一班": "一般",
    "周七十几周": "周期是几周",
    "班行": "班型",
}
VOICE_PRIORITY_KEYWORDS = [
    "初一",
    "初二",
    "初三",
    "高一",
    "高二",
    "高三",
    "数学",
    "英语",
    "语文",
    "物理",
    "化学",
    "生物",
    "同步巩固",
    "专题提分",
    "考前冲刺",
    "写作",
    "口语",
    "试听",
    "诊断",
    "收费",
    "价格",
    "一对一",
    "小班",
    "几何",
    "函数",
    "读后续写",
    "联系方式",
    "微信",
    "电话",
    "课程建议",
]


def _resolve_openai_compatible_llm() -> tuple[str, str, str]:
    stepfun_key = os.getenv("STEPFUN_API_KEY", "").strip()
    if stepfun_key:
        return (
            stepfun_key,
            os.getenv("STEPFUN_API_BASE", "https://api.stepfun.com/v1").strip(),
            os.getenv("STEPFUN_MODEL", "step-1-8k").strip(),
        )

    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if deepseek_key:
        return (
            deepseek_key,
            os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com").strip(),
            os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        )

    return ("your-api-key-here", "https://api.stepfun.com/v1", "step-1-8k")


class RAGService:
    def __init__(
        self,
        settings: Settings | None = None,
        tracker: DataTracker | None = None,
    ):
        self.settings = settings or load_settings()
        self.tracker = tracker or DataTracker(self.settings.db_path)
        self.api_key, self.api_base, self.model = _resolve_openai_compatible_llm()
        self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)
        self.chroma_client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        self.prompt_dir = self.settings.project_root / "prompts"
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.settings.collection_name,
            embedding_function=self.embedding_fn,
        )
        self._load_knowledge_base()

    def _resolve_knowledge_base_path(self) -> Path:
        preferred = self.settings.knowledge_base_dir / self.settings.knowledge_base_file
        if preferred.exists():
            return preferred
        legacy = self.settings.knowledge_base_dir / "knowledge_base.txt"
        return legacy if legacy.exists() else preferred

    def _load_knowledge_base(self) -> None:
        kb_path = self._resolve_knowledge_base_path()
        if not kb_path.exists():
            print(f"Knowledge base file not found: {kb_path}")
            return

        content = kb_path.read_text(encoding="utf-8")
        chunks = self._chunk_text(content)
        existing_ids = set(self.collection.get()["ids"]) if self.collection.count() > 0 else set()

        new_ids: list[str] = []
        new_docs: list[str] = []
        new_metadatas: list[dict] = []

        for chunk in chunks:
            chunk_id = hashlib.md5(chunk.encode("utf-8")).hexdigest()
            if chunk_id in existing_ids:
                continue
            metadata = self._infer_metadata(chunk)
            metadata["source_file"] = kb_path.name
            new_ids.append(chunk_id)
            new_docs.append(chunk)
            new_metadatas.append(metadata)

        if new_docs:
            self.collection.add(documents=new_docs, ids=new_ids, metadatas=new_metadatas)
            print(f"Added {len(new_docs)} new chunks to the knowledge base")

    @staticmethod
    def _is_major_heading(line: str) -> bool:
        return bool(re.match(r"^[一二三四五六七八九十]+、", line))

    @staticmethod
    def _is_sub_heading(line: str) -> bool:
        return bool(re.match(r"^(?:[A-Z]\.|[0-9]+）)", line))

    @classmethod
    def _chunk_text(cls, text: str, chunk_size: int = 480) -> list[str]:
        lines = [line.rstrip() for line in text.splitlines()]
        chunks: list[str] = []
        major_heading: str | None = None
        current_heading: str | None = None
        buffer: list[str] = []

        def flush() -> None:
            if not buffer and not current_heading:
                return

            parts = []
            if major_heading:
                parts.append(major_heading)
            if current_heading:
                parts.append(current_heading)
            parts.extend(item for item in buffer if item)
            chunk = "\n".join(parts).strip()
            if not chunk:
                buffer.clear()
                return

            if len(chunk) <= chunk_size:
                chunks.append(chunk)
            else:
                start = 0
                while start < len(chunk):
                    end = min(start + chunk_size, len(chunk))
                    chunks.append(chunk[start:end].strip())
                    if end >= len(chunk):
                        break
                    start = end
            buffer.clear()

        for raw_line in lines:
            line = raw_line.strip()
            if not line or set(line) == {"-"}:
                continue

            if cls._is_major_heading(line):
                flush()
                major_heading = line
                current_heading = None
                continue

            if cls._is_sub_heading(line):
                flush()
                current_heading = line
                continue

            buffer.append(line)

        flush()
        return [chunk for chunk in chunks if len(chunk) > 24]

    @staticmethod
    def _infer_metadata(text: str) -> dict[str, bool]:
        metadata: dict[str, bool] = {}
        for grade in GRADE_KEYWORDS:
            metadata[f"grade_{grade}"] = grade in text
        if "初一-初三" in text:
            for grade in ("初一", "初二", "初三"):
                metadata[f"grade_{grade}"] = True
        if "高一-高三" in text:
            for grade in ("高一", "高二", "高三"):
                metadata[f"grade_{grade}"] = True
        for subject in SUBJECT_KEYWORDS:
            metadata[f"subject_{subject}"] = subject in text
        for scenario in SCENARIO_KEYWORDS:
            metadata[f"scenario_{scenario}"] = scenario in text
        for course_type in COURSE_TYPE_KEYWORDS:
            metadata[f"course_type_{course_type}"] = course_type in text
        metadata["topic_course_cycle"] = "课程周期建议" in text or bool(re.search(r"\d-\d周", text))
        metadata["topic_cycle_guideline"] = "课程周期建议" in text
        metadata["topic_writing_related"] = any(keyword in text for keyword in WRITING_KEYWORDS)
        metadata["topic_lead_capture"] = any(keyword in text for keyword in LEAD_CAPTURE_KEYWORDS)
        metadata["topic_requirement_collection"] = (
            "先问：孩子年级" in text
            or ("孩子年级" in text and "目标" in text and "薄弱点" in text)
        )
        return metadata

    @staticmethod
    def _infer_query_filters(query: str) -> dict[str, bool]:
        filters: dict[str, bool] = {}
        info_collection_query = any(keyword in query for keyword in INFO_COLLECTION_QUERY_KEYWORDS)
        for grade in GRADE_KEYWORDS:
            if grade in query:
                filters[f"grade_{grade}"] = True
        for subject in SUBJECT_KEYWORDS:
            if subject in query:
                filters[f"subject_{subject}"] = True
        for scenario in SCENARIO_KEYWORDS:
            if scenario in query:
                filters[f"scenario_{scenario}"] = True
        if any(keyword in query for keyword in CYCLE_QUERY_KEYWORDS):
            filters["topic_course_cycle"] = True
            filters["topic_cycle_guideline"] = True
        if any(keyword in query for keyword in WRITING_KEYWORDS):
            filters["topic_writing_related"] = True
        if any(keyword in query for keyword in LEAD_CAPTURE_KEYWORDS) and not info_collection_query:
            filters["topic_lead_capture"] = True
        if info_collection_query:
            filters["topic_requirement_collection"] = True
        return filters

    @staticmethod
    def _format_history_text(history: list[dict]) -> str:
        lines: list[str] = []
        for item in history:
            role = item.get("role")
            prefix = "家长" if role == "user" else "顾问"
            content = item.get("content", "").strip()
            if content:
                lines.append(f"{prefix}: {content}")
        return "\n".join(lines)

    def _build_where_clause(self, filters: dict[str, bool]) -> dict | None:
        if not filters:
            return None
        conditions = [{key: value} for key, value in filters.items()]
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    @staticmethod
    def _extract_query_terms(query: str) -> list[str]:
        normalized = re.sub(r"[，。！？、,.!?：:（）()\-\s]", "", query)
        seeded_terms: list[str] = []
        all_keywords = (
            GRADE_KEYWORDS
            + SUBJECT_KEYWORDS
            + SCENARIO_KEYWORDS
            + COURSE_TYPE_KEYWORDS
            + WRITING_KEYWORDS
            + CYCLE_QUERY_KEYWORDS
            + INFO_COLLECTION_QUERY_KEYWORDS
        )
        for keyword in all_keywords:
            if keyword in query:
                seeded_terms.append(keyword)

        if len(seeded_terms) < 4:
            for width in (2, 3, 4):
                for index in range(max(len(normalized) - width + 1, 0)):
                    seeded_terms.append(normalized[index : index + width])

        unique_terms: list[str] = []
        for term in seeded_terms:
            if term and term not in unique_terms:
                unique_terms.append(term)
        return unique_terms[:16]

    @staticmethod
    def _normalize_voice_retrieval_query(query: str) -> str:
        normalized = query.strip()
        for source, target in VOICE_RETRIEVAL_REPLACEMENTS.items():
            normalized = normalized.replace(source, target)
        normalized = re.sub(r"\s+", "", normalized)
        return normalized

    @staticmethod
    def _extract_voice_priority_terms(query: str) -> list[str]:
        terms = [term for term in VOICE_PRIORITY_KEYWORDS if term in query]
        unique_terms: list[str] = []
        for term in terms:
            if term not in unique_terms:
                unique_terms.append(term)
        return unique_terms[:10]

    def _resolve_retrieval_plan(
        self,
        query: str,
        intent: str | None,
        input_mode: str,
        top_k: int | None,
        dense_weight_override: float | None,
    ) -> dict[str, object]:
        normalized_query = query
        candidate_k = self.settings.retrieval_candidate_k
        resolved_top_k = top_k or self.settings.retrieval_top_k
        dense_weight = self._normalize_dense_weight(
            dense_weight_override=dense_weight_override,
            default_dense_weight=self.settings.hybrid_dense_weight,
        )

        if input_mode == "voice":
            normalized_query = self._normalize_voice_retrieval_query(query)
            resolved_top_k = min(resolved_top_k, 1)
            if intent in {"price_quote", "trial_diagnosis", "schedule_teacher"}:
                candidate_k = min(self.settings.retrieval_candidate_k, 6)
                if dense_weight_override is None:
                    dense_weight = 0.62
            elif intent == "course_consult":
                candidate_k = min(self.settings.retrieval_candidate_k, 8)
                if dense_weight_override is None:
                    dense_weight = 0.68
            else:
                candidate_k = min(self.settings.retrieval_candidate_k, 6)
                if dense_weight_override is None:
                    dense_weight = 0.64

            priority_terms = self._extract_voice_priority_terms(normalized_query)
            if dense_weight_override is None and len(priority_terms) >= 3:
                dense_weight = max(0.45, dense_weight - 0.03)
        else:
            priority_terms = []
            resolved_top_k = min(resolved_top_k, 2)

        return {
            "normalized_query": normalized_query,
            "candidate_k": candidate_k,
            "top_k": resolved_top_k,
            "dense_weight": dense_weight,
            "priority_terms": priority_terms,
        }

    def _apply_hybrid_rerank(
        self,
        query: str,
        retrieved_documents: list[dict],
        dense_weight: float,
        input_mode: str = "text",
        priority_terms: list[str] | None = None,
    ) -> list[dict]:
        if not retrieved_documents:
            return retrieved_documents

        query_terms = self._extract_query_terms(query)
        sparse_weight = 1 - dense_weight
        query_filters = self._infer_query_filters(query)
        priority_terms = priority_terms or []

        reranked: list[dict] = []
        for item in retrieved_documents:
            content = item["content"]
            distance = item.get("distance")
            dense_score = 0.0 if distance is None else 1 / (1 + distance)
            matched_terms = sum(1 for term in query_terms if term and term in content)
            keyword_score = matched_terms / max(len(query_terms), 1)
            priority_match_count = sum(1 for term in priority_terms if term and term in content)
            metadata = dict(item.get("metadata") or {})
            metadata_match_count = sum(
                1 for key, value in query_filters.items() if value and metadata.get(key) is True
            )
            metadata_bonus = metadata_match_count * 0.05
            priority_bonus = priority_match_count * 0.12 if input_mode == "voice" else 0.0
            hybrid_score = round(
                dense_weight * dense_score + sparse_weight * keyword_score + metadata_bonus + priority_bonus,
                4,
            )
            metadata.update(
                {
                    "dense_score": round(dense_score, 4),
                    "keyword_score": round(keyword_score, 4),
                    "metadata_match_count": metadata_match_count,
                    "priority_match_count": priority_match_count,
                    "hybrid_score": hybrid_score,
                    "matched_terms": matched_terms,
                }
            )
            reranked.append(
                {
                    **item,
                    "metadata": metadata,
                    "_hybrid_score": hybrid_score,
                }
            )

        reranked.sort(
            key=lambda item: (
                -float(item["_hybrid_score"]),
                -int(item["metadata"].get("metadata_match_count", 0)),
                -int(item["metadata"].get("matched_terms", 0)),
                float(item.get("distance") if item.get("distance") is not None else 999999.0),
                item["content"],
            )
        )
        for index, item in enumerate(reranked, start=1):
            item["rank"] = index
            item.pop("_hybrid_score", None)
        return reranked

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        dense_weight_override: float | None = None,
        intent: str | None = None,
        input_mode: str = "text",
    ) -> tuple[list[dict], bool, dict]:
        if self.collection.count() == 0:
            return [], False, {"metadata_filter": {}, "filter_relaxed": False}

        retrieval_plan = self._resolve_retrieval_plan(
            query=query,
            intent=intent,
            input_mode=input_mode,
            top_k=top_k,
            dense_weight_override=dense_weight_override,
        )
        normalized_query = str(retrieval_plan["normalized_query"])
        candidate_k = int(retrieval_plan["candidate_k"])
        resolved_top_k = int(retrieval_plan["top_k"])
        dense_weight = float(retrieval_plan["dense_weight"])
        priority_terms = list(retrieval_plan["priority_terms"])

        query_filters = self._infer_query_filters(normalized_query)
        where = self._build_where_clause(query_filters)

        def _run_query(active_where: dict | None):
            return self.collection.query(
                query_texts=[normalized_query],
                n_results=min(candidate_k, self.collection.count()),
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

        retrieval_documents = self._apply_hybrid_rerank(
            query=normalized_query,
            retrieved_documents=retrieval_documents,
            dense_weight=dense_weight,
            input_mode=input_mode,
            priority_terms=priority_terms,
        )[:resolved_top_k]
        first_distance = distances[0] if distances else None
        kb_hit = first_distance is not None and first_distance <= self.settings.retrieval_threshold
        return retrieval_documents, kb_hit, {
            "metadata_filter": query_filters,
            "filter_relaxed": filter_relaxed,
            "hybrid_dense_weight": dense_weight,
            "normalized_query": normalized_query,
            "retrieval_candidate_k": candidate_k,
            "retrieval_top_k": resolved_top_k,
            "priority_terms": priority_terms,
            "input_mode": input_mode,
        }

    def _load_prompt_file(self, filename: str) -> str | None:
        prompt_path = self.prompt_dir / filename
        if not prompt_path.exists():
            return None
        return prompt_path.read_text(encoding="utf-8").strip()

    @staticmethod
    def _normalize_dense_weight(
        dense_weight_override: float | None,
        default_dense_weight: float,
    ) -> float:
        if dense_weight_override is None:
            return default_dense_weight
        return max(0.0, min(1.0, dense_weight_override))

    def _resolve_model_variant(
        self,
        requested_variant: str | None,
    ) -> tuple[str, str | None]:
        normalized = (requested_variant or "aligned").strip().lower()
        if normalized == "tuned":
            tuned_prompt = self.prompt_dir / PROMPT_FILE_BY_VARIANT["tuned"]
            if tuned_prompt.exists():
                return "tuned", None
            return "aligned", "tuned_unavailable_fallback_to_aligned"
        if normalized == "base":
            return "base", None
        return "aligned", None

    @staticmethod
    def _default_system_prompt() -> str:
        return (
            "你是“实时语音家教顾问”，服务对象是有初高中选课和提分需求的家长。"
            "请优先依据知识库回答，不要编造课程价格、排课时段、师资承诺。"
            "回答时要亲切、专业、分点清晰，尽量先确认年级、科目、问题类型和目标。"
            "当知识库信息不足时，要明确说明不确定，并引导家长预约试听课、诊断课或联系人工顾问。"
            "不要承诺保分、保升学结果。"
        )

    def _build_system_prompt(
        self,
        system_prompt_override: str | None = None,
        model_variant: str | None = None,
    ) -> tuple[str, str, str | None]:
        prompt = (system_prompt_override or "").strip()
        if prompt:
            return prompt, "custom_override", None

        actual_variant, fallback_reason = self._resolve_model_variant(model_variant)
        prompt_filename = PROMPT_FILE_BY_VARIANT.get(actual_variant)
        if prompt_filename:
            variant_prompt = self._load_prompt_file(prompt_filename)
            if variant_prompt:
                return variant_prompt, actual_variant, fallback_reason

        if actual_variant == "base":
            fallback_reason = fallback_reason or "base_prompt_missing_fallback_to_default"
        elif actual_variant == "aligned":
            fallback_reason = fallback_reason or "aligned_prompt_missing_fallback_to_default"
        else:
            fallback_reason = fallback_reason or "prompt_missing_fallback_to_default"
        return self._default_system_prompt(), actual_variant, fallback_reason

    @staticmethod
    def _build_user_prompt(
        user_question: str,
        history_text: str,
        retrieved_documents: list[dict],
    ) -> str:
        if retrieved_documents:
            context = "\n\n".join(
                f"[{item['rank']}] {item['content']}" for item in retrieved_documents
            )
        else:
            context = "未命中高置信度知识片段。"

        prompt_parts = [f"知识片段：\n{context}"]
        if history_text:
            prompt_parts.append(f"历史：\n{history_text}")
        prompt_parts.append(f"问题：{user_question}")
        prompt_parts.append(
            "请直接给出适合家长理解的纯文本简洁回答，不要使用 Markdown、星号、编号列表或表格。"
            "优先保留推荐课程、适用年级、学习周期和一句下一步建议。"
        )
        return "\n\n".join(prompt_parts)

    @staticmethod
    def _normalize_answer_text(answer: str) -> str:
        cleaned = answer.replace("**", "").replace("__", "").replace("`", "")
        cleaned = cleaned.replace("\r\n", "\n")
        cleaned = re.sub(r"^[ \t]*[-*•]+[ \t]*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"^[ \t]*#+[ \t]*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned = "\n".join(line.strip() for line in cleaned.splitlines())
        cleaned = re.sub(r"\n{2,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _resolve_generation_max_tokens(intent: str) -> int:
        if intent == "price_quote":
            return 120
        if intent == "trial_diagnosis":
            return 120
        if intent == "course_consult":
            return 140
        if intent == "other":
            return 140
        return 130

    @staticmethod
    def _resolve_generation_temperature(intent: str) -> float:
        if intent in {"price_quote", "trial_diagnosis"}:
            return 0.15
        if intent == "course_consult":
            return 0.2
        return 0.2

    @staticmethod
    def _extract_query_grade(query: str) -> str | None:
        for grade in GRADE_KEYWORDS:
            if grade in query:
                return grade
        return None

    @staticmethod
    def _extract_query_subject(query: str) -> str | None:
        for subject in SUBJECT_KEYWORDS:
            if subject in query:
                return subject
        return None

    @staticmethod
    def _detect_course_type(query: str) -> str:
        if any(keyword in query for keyword in ("竞赛", "拔高")):
            return "拔高/竞赛"
        if any(keyword in query for keyword in ("写作", "口语", "作文", "读后续写")):
            return "写作/口语专项"
        if any(keyword in query for keyword in ("冲刺", "期末", "中考", "高考", "考前")):
            return "考前冲刺"
        if any(keyword in query for keyword in ("几何", "方程", "函数", "专题", "提分", "压轴")):
            return "专题提分"
        return "同步巩固"

    @staticmethod
    def _extract_price_lines(retrieved_documents: list[dict]) -> list[str]:
        lines: list[str] = []
        for item in retrieved_documents:
            for line in item["content"].splitlines():
                normalized = line.strip()
                if "元/小时" in normalized or "价格：" in normalized:
                    if normalized not in lines:
                        lines.append(normalized)
        return lines

    def _select_generation_documents(self, intent: str, retrieved_documents: list[dict]) -> list[dict]:
        if not retrieved_documents:
            return []
        if intent in {"price_quote", "trial_diagnosis"}:
            limit = 1
        elif intent == "course_consult":
            limit = 2
        else:
            limit = 2
        selected: list[dict] = []
        for item in retrieved_documents[:limit]:
            selected.append(
                {
                    **item,
                    "content": item["content"][:180],
                }
            )
        return selected

    def _build_fast_answer(
        self,
        intent: str,
        user_question: str,
        retrieved_documents: list[dict],
        kb_hit: bool,
    ) -> str | None:
        if not kb_hit or not retrieved_documents:
            return None

        grade = self._extract_query_grade(user_question) or "当前年级"
        subject = self._extract_query_subject(user_question) or "当前科目"
        course_type = self._detect_course_type(user_question)
        cycle = COURSE_CYCLE_BY_TYPE.get(course_type, "建议先按2到4周安排")

        if intent == "price_quote":
            price_lines = self._extract_price_lines(retrieved_documents)
            if not price_lines:
                return None
            course_price_line = next((line for line in price_lines if course_type in line), price_lines[0])
            return (
                f"关于{grade}{subject}的收费，当前最相关的是：{course_price_line}。"
                f"如果您告诉我孩子目前基础和目标，我可以继续帮您判断更适合哪种班型。"
            )

        if intent == "trial_diagnosis":
            return (
                "可以先安排一次试听和诊断，先看孩子当前基础，再决定后续课程。"
                "下一步建议：您留个电话或微信，我帮您安排老师和时间。"
            )

        if intent == "course_consult":
            return (
                f"结合您现在提供的信息，建议先从{course_type}开始。"
                f"{course_type}更适合{grade}{subject}当前这个阶段，{cycle}。"
                "下一步建议：您再告诉我孩子最薄弱的题型或章节，我可以把建议收得更具体。"
            )

        return None

    def _generate_answer(
        self,
        user_question: str,
        history_text: str,
        retrieved_documents: list[dict],
        kb_hit: bool,
        system_prompt: str,
        intent: str,
    ) -> tuple[str, str | None, float]:
        fallback_reason = None if kb_hit else "knowledge_base_low_confidence"
        selected_documents = self._select_generation_documents(intent, retrieved_documents)
        user_prompt = self._build_user_prompt(
            user_question=user_question,
            history_text=history_text,
            retrieved_documents=selected_documents,
        )
        max_tokens = self._resolve_generation_max_tokens(intent)
        temperature = self._resolve_generation_temperature(intent)

        try:
            llm_started_at = time.perf_counter()
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            llm_elapsed_ms = round((time.perf_counter() - llm_started_at) * 1000, 2)
            answer = self._normalize_answer_text(response.choices[0].message.content.strip())
        except Exception as error:
            fallback_reason = "llm_error"
            llm_elapsed_ms = 0.0
            answer = f"抱歉，顾问服务暂时不可用，请稍后再试。（错误：{error}）"

        return answer, fallback_reason, llm_elapsed_ms

    @staticmethod
    def _build_lead_capture_fields(reason: str) -> list[str]:
        base_fields = ["年级", "学科", "核心诉求", "联系方式"]
        if reason == "user_requested_callback":
            return ["联系方式", "年级", "核心诉求", "回访时间偏好"]
        if reason in {"result_commitment", "pricing_commitment", "schedule_commitment"}:
            return ["年级", "学科", "目标", "核心诉求", "联系方式"]
        return [*base_fields, "薄弱点"]

    @staticmethod
    def _build_lead_capture_answer(reason: str) -> str:
        if reason == "user_requested_callback":
            return (
                "好的，这类情况我先不展开推荐了。"
                "为了方便课程顾问后续准确跟进，请您直接留下孩子年级、核心诉求、联系方式和方便回访的时间，我们会尽快联系您。"
            )
        if reason == "result_commitment":
            return (
                "这类提分结果我这边不能直接做承诺。"
                "为了给您更稳妥的评估，建议您留下孩子年级、学科、当前目标、主要薄弱点和联系方式，后续由课程顾问结合情况和您详细沟通。"
            )
        if reason == "pricing_commitment":
            return (
                "个性化优惠和最终方案我这边先不直接拍板。"
                "您可以留下孩子年级、关注科目、当前诉求和联系方式，后续由课程顾问根据实际情况和您确认。"
            )
        if reason == "schedule_commitment":
            return (
                "具体老师和排课时间我这边先不直接承诺。"
                "为了后续准确安排，建议您留下孩子年级、学科、当前需求、联系方式和方便回访的时间，我们会尽快帮您确认。"
            )
        return (
            "这个问题我先不强答。"
            "为了给您更准确的建议，建议先留下孩子年级、学科、主要薄弱点、核心诉求和联系方式，后续由课程顾问和您详细沟通。"
        )

    @staticmethod
    def _detect_lead_capture_reason(user_question: str, kb_hit: bool, intent: str | None = None) -> str | None:
        info_collection_query = any(keyword in user_question for keyword in INFO_COLLECTION_QUERY_KEYWORDS)
        if any(keyword in user_question for keyword in USER_CALLBACK_KEYWORDS):
            return "user_requested_callback"
        if any(keyword in user_question for keyword in RESULT_COMMITMENT_KEYWORDS):
            return "result_commitment"
        if any(keyword in user_question for keyword in PRICING_COMMITMENT_KEYWORDS):
            return "pricing_commitment"
        if any(keyword in user_question for keyword in SCHEDULE_COMMITMENT_KEYWORDS) and not info_collection_query:
            return "schedule_commitment"
        if intent == "trial_diagnosis":
            return None
        if not kb_hit:
            return "knowledge_base_low_confidence"
        return None

    def _resolve_intent(self, message: str, history_text: str) -> str:
        intent_model = (os.getenv("INTENT_MODEL") or "").strip() or self.model
        return resolve_intent(
            text=message,
            history_text=history_text,
            client=self.client,
            model=intent_model,
        )

    def text_chat(
        self,
        message: str,
        conversation_id: str | None = None,
        model_variant: str | None = None,
        dense_weight: float | None = None,
        system_prompt_override: str | None = None,
        persist: bool = True,
        input_mode: str = "text",
    ) -> TextChatResponse:
        started_at = time.perf_counter()
        conversation_id = conversation_id or (
            self.tracker.new_conversation_id() if persist else f"eval_{uuid4().hex[:12]}"
        )
        history = self.tracker.get_recent_history(conversation_id) if persist else []
        history_text = self._format_history_text(history)
        demo_reply = resolve_demo_flow_reply(message=message, history=history)
        if demo_reply:
            response_time_ms = int((time.perf_counter() - started_at) * 1000)
            filters = {
                "intent": "course_consult",
                "demo_flow_id": demo_reply.flow_id,
                "demo_flow_stage": demo_reply.stage,
                "metadata_filter": {},
                "filter_relaxed": False,
                "hybrid_dense_weight": self.settings.hybrid_dense_weight,
                "input_mode": input_mode,
                "model_variant": model_variant or "aligned",
            }
            if persist:
                trace_id = self.tracker.save_retrieval_trace(
                    conversation_id=conversation_id,
                    query_text=message,
                    history_text=history_text,
                    kb_hit=True,
                    top_k=0,
                    threshold=self.settings.retrieval_threshold,
                    filters=filters,
                    retrieved_documents=[],
                )
                self.tracker.log_conversation(
                    conversation_id=conversation_id,
                    input_mode=input_mode,
                    user_question=message,
                    assistant_response=demo_reply.answer,
                    response_time_ms=response_time_ms,
                    kb_hit=True,
                    trace_id=trace_id,
                    retrieved_documents=[],
                    intent="course_consult",
                    fallback_reason=f"demo_flow_{demo_reply.stage}",
                    recommended_action=demo_reply.recommended_action,
                    lead_capture_fields=list(demo_reply.lead_capture_fields),
                )
            else:
                trace_id = f"eval_trace_{uuid4().hex[:12]}"
            return TextChatResponse(
                conversation_id=conversation_id,
                intent="course_consult",
                answer=demo_reply.answer,
                kb_hit=True,
                response_time_ms=response_time_ms,
                timing_breakdown={"demo_flow_ms": float(response_time_ms), "total_ms": float(response_time_ms)},
                retrieval_trace_id=trace_id,
                retrieval_documents=[],
                recommended_action=demo_reply.recommended_action,
                lead_capture_fields=list(demo_reply.lead_capture_fields),
                fallback_reason=f"demo_flow_{demo_reply.stage}",
                model_variant=model_variant or "aligned",
                dense_weight_used=self.settings.hybrid_dense_weight,
                variant_fallback_reason=None,
            )
        intent_started_at = time.perf_counter()
        intent = self._resolve_intent(message=message, history_text=history_text)
        intent_elapsed_ms = round((time.perf_counter() - intent_started_at) * 1000, 2)
        contact_summary = extract_contact_summary(message)
        system_prompt, actual_variant, variant_fallback_reason = self._build_system_prompt(
            system_prompt_override=system_prompt_override,
            model_variant=model_variant,
        )
        actual_dense_weight = self._normalize_dense_weight(
            dense_weight_override=dense_weight,
            default_dense_weight=self.settings.hybrid_dense_weight,
        )
        retrieval_started_at = time.perf_counter()
        if intent in RAG_INTENTS:
            retrieved_documents, kb_hit, filters = self.retrieve(
                query=message,
                dense_weight_override=dense_weight,
                intent=intent,
                input_mode=input_mode,
            )
        else:
            retrieved_documents = []
            kb_hit = False
            filters = {
                "metadata_filter": {},
                "filter_relaxed": False,
                "hybrid_dense_weight": actual_dense_weight,
                "input_mode": input_mode,
            }
        retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started_at) * 1000, 2)
        filters["intent"] = intent
        filters["contact_detected"] = bool(contact_summary)
        filters["model_variant"] = actual_variant
        if variant_fallback_reason:
            filters["variant_fallback_reason"] = variant_fallback_reason
        actual_dense_weight = float(filters.get("hybrid_dense_weight", self.settings.hybrid_dense_weight))
        if persist:
            trace_id = self.tracker.save_retrieval_trace(
                conversation_id=conversation_id,
                query_text=message,
                history_text=history_text,
                kb_hit=kb_hit,
                top_k=int(filters.get("retrieval_top_k", self.settings.retrieval_top_k)),
                threshold=self.settings.retrieval_threshold,
                filters=filters,
                retrieved_documents=retrieved_documents,
            )
        else:
            trace_id = f"eval_trace_{uuid4().hex[:12]}"
        recommended_action = "answer"
        lead_capture_fields: list[str] = []
        generation_elapsed_ms = 0.0
        if intent in {"complaint", "policy_contract"}:
            recommended_action = "lead_capture"
            lead_capture_fields = ["事由说明", "联系方式", "年级"]
            answer = build_escalation_reply(
                kind="complaint" if intent == "complaint" else "policy",
                has_contact=bool(contact_summary),
                user_gave_detail=user_message_has_substance(message),
            )
            fallback_reason = f"intent_{intent}"
        elif intent == "human_or_contact":
            recommended_action = "lead_capture"
            lead_capture_fields = ["联系方式", "年级", "学科", "核心诉求"]
            answer = build_human_or_contact_reply(has_contact=bool(contact_summary))
            fallback_reason = "intent_human_or_contact"
        elif intent == "schedule_teacher":
            recommended_action = "lead_capture"
            lead_capture_fields = ["年级", "学科", "当前需求", "联系方式", "回访时间偏好"]
            answer = self._build_lead_capture_answer("schedule_commitment")
            fallback_reason = "intent_schedule_teacher"
        elif intent == "chitchat":
            answer = build_chitchat_reply()
            fallback_reason = None
        else:
            lead_capture_reason = self._detect_lead_capture_reason(message, kb_hit, intent)
            if lead_capture_reason:
                recommended_action = "lead_capture"
                lead_capture_fields = self._build_lead_capture_fields(lead_capture_reason)
                answer = self._build_lead_capture_answer(lead_capture_reason)
                fallback_reason = lead_capture_reason
            else:
                fast_answer = self._build_fast_answer(
                    intent=intent,
                    user_question=message,
                    retrieved_documents=retrieved_documents,
                    kb_hit=kb_hit,
                )
                if fast_answer:
                    answer = fast_answer
                    fallback_reason = "fast_path_response"
                else:
                    answer, fallback_reason, generation_elapsed_ms = self._generate_answer(
                        user_question=message,
                        history_text=history_text,
                        retrieved_documents=retrieved_documents,
                        kb_hit=kb_hit,
                        system_prompt=system_prompt,
                        intent=intent,
                    )
        response_time_ms = int((time.perf_counter() - started_at) * 1000)
        timing_breakdown = {
            "intent_ms": intent_elapsed_ms,
            "retrieval_ms": retrieval_elapsed_ms,
            "generation_ms": generation_elapsed_ms,
            "total_ms": float(response_time_ms),
        }
        if persist:
            self.tracker.log_conversation(
                conversation_id=conversation_id,
                input_mode=input_mode,
                user_question=message,
                assistant_response=answer,
                response_time_ms=response_time_ms,
                kb_hit=kb_hit,
                trace_id=trace_id,
                retrieved_documents=retrieved_documents,
                intent=intent,
                fallback_reason=fallback_reason,
                recommended_action=recommended_action,
                lead_capture_fields=lead_capture_fields,
            )
        return TextChatResponse(
            conversation_id=conversation_id,
            intent=intent,
            answer=answer,
            kb_hit=kb_hit,
            response_time_ms=response_time_ms,
            timing_breakdown=timing_breakdown,
            retrieval_trace_id=trace_id,
            retrieval_documents=[RetrievalDocument(**item) for item in retrieved_documents],
            recommended_action=recommended_action,
            lead_capture_fields=lead_capture_fields,
            fallback_reason=fallback_reason,
            model_variant=actual_variant,
            dense_weight_used=actual_dense_weight,
            variant_fallback_reason=variant_fallback_reason,
        )

    def voice_session(
        self,
        audio_path: str,
        voice_handler: VoiceHandler,
        conversation_id: str | None = None,
        model_variant: str | None = None,
        dense_weight: float | None = None,
        generate_audio: bool = True,
    ) -> VoiceSessionResponse:
        voice_started_at = time.perf_counter()
        conversation_id = conversation_id or self.tracker.new_conversation_id()
        _, actual_variant, variant_fallback_reason = self._build_system_prompt(
            model_variant=model_variant,
        )
        actual_dense_weight = self._normalize_dense_weight(
            dense_weight_override=dense_weight,
            default_dense_weight=self.settings.hybrid_dense_weight,
        )
        stt_started_at = time.perf_counter()
        transcript = voice_handler.speech_to_text(audio_path)
        stt_elapsed_ms = round((time.perf_counter() - stt_started_at) * 1000, 2)
        if not transcript:
            return VoiceSessionResponse(
                conversation_id=conversation_id,
                intent="other",
                transcript="",
                answer="语音识别失败，请重试或改用文字输入。",
                kb_hit=False,
                response_time_ms=0,
                timing_breakdown={"stt_ms": stt_elapsed_ms, "text_chat_ms": 0.0, "tts_ms": 0.0, "total_ms": stt_elapsed_ms},
                retrieval_trace_id="",
                retrieval_documents=[],
                recommended_action="lead_capture",
                lead_capture_fields=["联系方式", "年级", "学科", "核心诉求"],
                audio_output_path=None,
                fallback_reason="stt_error",
                model_variant=actual_variant,
                dense_weight_used=actual_dense_weight,
                variant_fallback_reason=variant_fallback_reason,
            )

        text_chat_started_at = time.perf_counter()
        chat_response = self.text_chat(
            message=transcript,
            conversation_id=conversation_id,
            model_variant=model_variant,
            dense_weight=dense_weight,
            input_mode="voice",
        )
        text_chat_elapsed_ms = round((time.perf_counter() - text_chat_started_at) * 1000, 2)
        tts_elapsed_ms = 0.0
        audio_output_path = None
        if generate_audio:
            tts_started_at = time.perf_counter()
            audio_output_path = voice_handler.text_to_speech(chat_response.answer)
            tts_elapsed_ms = round((time.perf_counter() - tts_started_at) * 1000, 2)
        total_voice_elapsed_ms = int((time.perf_counter() - voice_started_at) * 1000)
        timing_breakdown = {
            "stt_ms": stt_elapsed_ms,
            "text_chat_ms": text_chat_elapsed_ms,
            "tts_ms": tts_elapsed_ms,
            "total_ms": float(total_voice_elapsed_ms),
        }

        self.tracker.update_voice_transcript(
            conversation_id=chat_response.conversation_id,
            trace_id=chat_response.retrieval_trace_id,
            transcript=transcript,
        )

        return VoiceSessionResponse(
            conversation_id=chat_response.conversation_id,
            intent=chat_response.intent,
            transcript=transcript,
            answer=chat_response.answer,
            kb_hit=chat_response.kb_hit,
            response_time_ms=total_voice_elapsed_ms,
            timing_breakdown=timing_breakdown,
            retrieval_trace_id=chat_response.retrieval_trace_id,
            retrieval_documents=chat_response.retrieval_documents,
            recommended_action=chat_response.recommended_action,
            lead_capture_fields=chat_response.lead_capture_fields,
            audio_output_path=audio_output_path,
            fallback_reason=chat_response.fallback_reason,
            model_variant=chat_response.model_variant,
            dense_weight_used=chat_response.dense_weight_used,
            variant_fallback_reason=chat_response.variant_fallback_reason,
        )
