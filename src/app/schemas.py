from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ModelVariant = Literal["base", "aligned", "tuned"]
IntentId = Literal[
    "course_consult",
    "price_quote",
    "trial_diagnosis",
    "schedule_teacher",
    "policy_contract",
    "complaint",
    "human_or_contact",
    "chitchat",
    "other",
]
FeedbackCategory = Literal["agent_ux", "course", "other"]


class RetrievalDocument(BaseModel):
    rank: int
    content: str
    distance: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TextChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Current user message.")
    conversation_id: str | None = Field(
        default=None,
        description="Optional conversation id. A new one is created when omitted.",
    )
    model_variant: ModelVariant = Field(
        default="aligned",
        description="Prompt / application variant for this request.",
    )
    dense_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional hybrid dense retrieval weight override.",
    )


class TextChatResponse(BaseModel):
    conversation_id: str
    intent: IntentId
    answer: str
    kb_hit: bool
    response_time_ms: int
    timing_breakdown: dict[str, float] = Field(default_factory=dict)
    retrieval_trace_id: str
    retrieval_documents: list[RetrievalDocument]
    recommended_action: str = "answer"
    lead_capture_fields: list[str] = Field(default_factory=list)
    fallback_reason: str | None = None
    model_variant: str = Field(description="Actual variant applied to this response.")
    dense_weight_used: float = Field(description="Hybrid dense retrieval weight actually used.")
    variant_fallback_reason: str | None = Field(
        default=None,
        description="Why the requested variant was not applied exactly as requested.",
    )


class VoiceSessionResponse(BaseModel):
    conversation_id: str
    intent: IntentId
    transcript: str
    answer: str
    kb_hit: bool
    response_time_ms: int
    timing_breakdown: dict[str, float] = Field(default_factory=dict)
    retrieval_trace_id: str
    retrieval_documents: list[RetrievalDocument]
    recommended_action: str = "answer"
    lead_capture_fields: list[str] = Field(default_factory=list)
    audio_output_path: str | None = None
    fallback_reason: str | None = None
    model_variant: str = Field(description="Actual variant applied to this response.")
    dense_weight_used: float = Field(description="Hybrid dense retrieval weight actually used.")
    variant_fallback_reason: str | None = Field(
        default=None,
        description="Why the requested variant was not applied exactly as requested.",
    )


class TextToSpeechRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text content that should be converted to speech.")


class TextToSpeechResponse(BaseModel):
    audio_output_path: str | None = None
    response_time_ms: int


class RetrievalTraceResponse(BaseModel):
    trace_id: str
    conversation_id: str
    query_text: str
    history_text: str
    kb_hit: bool
    top_k: int
    threshold: float
    filters: dict[str, Any] = Field(default_factory=dict)
    retrieved_documents: list[RetrievalDocument]
    created_at: str


class RecentConversationItem(BaseModel):
    conversation_id: str
    created_at: str
    input_mode: str
    intent: str | None = None
    user_question: str
    transcript: str | None = None
    assistant_response: str
    kb_hit: bool
    response_time_ms: int
    trace_id: str
    fallback_reason: str | None = None


class ConversationMetricsResponse(BaseModel):
    total_conversations: int
    avg_response_time_ms: int
    kb_hit_rate: float
    today_conversations: int
    satisfaction_count: int = 0
    satisfaction_avg: float = 0.0
    lead_capture_count: int = 0
    voice_sessions: int = 0
    text_sessions: int = 0
    recent_conversations: list[RecentConversationItem]


class FeedbackSubmitRequest(BaseModel):
    conversation_id: str | None = Field(default=None, description="Conversation id to bind this feedback to.")
    stars: int = Field(..., ge=1, le=5)
    feedback: str = Field(default="", max_length=500)
    trigger: str = Field(default="manual")
    feedback_category: FeedbackCategory | None = Field(default=None)


class FeedbackSubmitResponse(BaseModel):
    success: bool = True
    feedback_id: int
    conversation_id: str | None = None
    feedback_count: int
    avg_stars: float
    feedback_category: FeedbackCategory


class AdminIntentBucket(BaseModel):
    intent: str
    count: int


class AdminFeedbackItem(BaseModel):
    id: int
    conversation_id: str | None = None
    created_at: str
    stars: int
    feedback: str
    trigger: str
    feedback_category: FeedbackCategory


class AdminLeadCaptureItem(BaseModel):
    conversation_id: str
    created_at: str
    intent: str | None = None
    user_question: str
    assistant_response: str
    fallback_reason: str | None = None
    lead_capture_fields: list[str] = Field(default_factory=list)


class AdminConversationItem(BaseModel):
    conversation_id: str
    created_at: str
    input_mode: str
    intent: str | None = None
    user_question: str
    transcript: str | None = None
    assistant_response: str
    kb_hit: bool
    response_time_ms: int
    trace_id: str
    fallback_reason: str | None = None
    recommended_action: str = "answer"


class AdminDashboardResponse(BaseModel):
    total_conversations: int
    avg_response_time_ms: int
    kb_hit_rate: float
    today_conversations: int
    satisfaction_count: int
    satisfaction_avg: float
    lead_capture_count: int
    voice_sessions: int
    text_sessions: int
    intent_distribution: list[AdminIntentBucket]
    recent_feedback: list[AdminFeedbackItem]
    recent_lead_captures: list[AdminLeadCaptureItem]
    recent_conversations: list[AdminConversationItem]


class ApiErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    details: dict[str, Any] | list[dict[str, Any]] | None = None


class ApiErrorResponse(BaseModel):
    success: bool = False
    error: ApiErrorDetail
