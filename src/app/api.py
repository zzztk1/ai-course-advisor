from __future__ import annotations

import mimetypes
import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import load_settings
from .rag import RAGService
from .schemas import (
    AdminDashboardResponse,
    ApiErrorResponse,
    ConversationMetricsResponse,
    FeedbackSubmitRequest,
    FeedbackSubmitResponse,
    RetrievalTraceResponse,
    TextChatRequest,
    TextChatResponse,
    TextToSpeechRequest,
    TextToSpeechResponse,
    VoiceSessionResponse,
)
from .tracker import DataTracker
from .voice import VoiceHandler

load_dotenv()

settings = load_settings()
tracker = DataTracker(settings.db_path)
voice_handler = VoiceHandler()
rag_service = RAGService(settings=settings, tracker=tracker)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
FRONTEND_INDEX_FILE = FRONTEND_DIST_DIR / "index.html"


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: dict | list[dict] | None = None,
) -> JSONResponse:
    payload = ApiErrorResponse(
        success=False,
        error={
            "code": code,
            "message": message,
            "request_id": f"req_{uuid4().hex[:12]}",
            "details": details,
        },
    )
    return JSONResponse(status_code=status_code, content=jsonable_encoder(payload))


def _resolve_audio_file_path(path_value: str) -> Path:
    raw_path = path_value.strip()
    if not raw_path:
        raise HTTPException(
            status_code=400,
            detail={"code": "audio_path_required", "message": "Audio path is required."},
        )

    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_audio_path", "message": "Audio path must be absolute."},
        )

    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail={"code": "audio_not_found", "message": "Audio file not found."},
        ) from error

    allowed_root = Path(tempfile.gettempdir()).resolve()
    if allowed_root != resolved and allowed_root not in resolved.parents:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "audio_path_forbidden",
                "message": "Audio path is outside the allowed temp directory.",
            },
        )

    if resolved.suffix.lower() not in {".mp3", ".wav", ".ogg", ".m4a", ".webm"}:
        raise HTTPException(
            status_code=400,
            detail={"code": "unsupported_audio_type", "message": "Unsupported audio file type."},
        )

    return resolved


ERROR_RESPONSES = {
    400: {"model": ApiErrorResponse, "description": "Bad request."},
    403: {"model": ApiErrorResponse, "description": "Forbidden."},
    404: {"model": ApiErrorResponse, "description": "Resource not found."},
    422: {"model": ApiErrorResponse, "description": "Validation error."},
    500: {"model": ApiErrorResponse, "description": "Internal server error."},
}

app = FastAPI(
    title="AI 实时语音家教顾问 API",
    version="0.3.0",
    description=(
        "项目1升级版后端接口。当前提供 text_chat、voice_session、"
        "retrieval_trace、conversation_metrics 等核心能力。"
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_origin_regex=r"^https?://([a-z0-9-]+\.)?(loca\.lt|ngrok-free\.app|trycloudflare\.com)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (FRONTEND_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST_DIR / "assets"), name="frontend-assets")


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict):
        code = str(detail.get("code", "http_error"))
        message = str(detail.get("message", "Request failed."))
        details = detail.get("details")
    else:
        code = "http_error"
        message = str(detail)
        details = None
    return _error_response(
        status_code=exc.status_code,
        code=code,
        message=message,
        details=details,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    return _error_response(
        status_code=422,
        code="validation_error",
        message="Request validation failed.",
        details=exc.errors(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    return _error_response(
        status_code=500,
        code="internal_server_error",
        message="Unexpected server error.",
        details={"exception_type": exc.__class__.__name__},
    )


@app.get("/")
async def root():
    if FRONTEND_INDEX_FILE.exists():
        return FileResponse(FRONTEND_INDEX_FILE)
    return {
        "service": "ai-customer-service",
        "message": "Project 1 backend is running.",
        "docs": "/docs",
    }


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/api/text-chat", response_model=TextChatResponse, responses=ERROR_RESPONSES)
async def text_chat(payload: TextChatRequest) -> TextChatResponse:
    return rag_service.text_chat(
        message=payload.message,
        conversation_id=payload.conversation_id,
        model_variant=payload.model_variant,
        dense_weight=payload.dense_weight,
    )


@app.post("/api/voice-session", response_model=VoiceSessionResponse, responses=ERROR_RESPONSES)
async def voice_session(
    audio: UploadFile = File(...),
    conversation_id: str | None = Form(default=None),
    model_variant: str = Form(default="aligned"),
    dense_weight: float | None = Form(default=None),
    generate_audio: bool = Form(default=True),
) -> VoiceSessionResponse:
    suffix = Path(audio.filename or "voice.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(await audio.read())
        temp_path = temp_file.name

    try:
        return rag_service.voice_session(
            audio_path=temp_path,
            voice_handler=voice_handler,
            conversation_id=conversation_id,
            model_variant=model_variant,
            dense_weight=dense_weight,
            generate_audio=generate_audio,
        )
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/api/text-to-speech", response_model=TextToSpeechResponse, responses=ERROR_RESPONSES)
async def text_to_speech(payload: TextToSpeechRequest) -> TextToSpeechResponse:
    started_at = time.perf_counter()
    audio_output_path = voice_handler.text_to_speech(payload.text)
    response_time_ms = int((time.perf_counter() - started_at) * 1000)
    return TextToSpeechResponse(
        audio_output_path=audio_output_path,
        response_time_ms=response_time_ms,
    )


@app.get("/api/audio", responses=ERROR_RESPONSES)
async def audio_stream(path: str) -> FileResponse:
    audio_path = _resolve_audio_file_path(path)
    media_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"
    return FileResponse(
        path=audio_path,
        media_type=media_type,
        filename=audio_path.name,
    )


@app.get(
    "/api/retrieval-trace/{trace_id}",
    response_model=RetrievalTraceResponse,
    responses=ERROR_RESPONSES,
)
async def retrieval_trace(trace_id: str) -> RetrievalTraceResponse:
    trace = tracker.get_retrieval_trace(trace_id)
    if trace is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "trace_not_found", "message": "Trace not found."},
        )
    return trace


@app.get("/api/conversation-metrics", response_model=ConversationMetricsResponse, responses=ERROR_RESPONSES)
async def conversation_metrics() -> ConversationMetricsResponse:
    stats = tracker.get_statistics()
    return ConversationMetricsResponse(**stats)


@app.post("/api/feedback", response_model=FeedbackSubmitResponse, responses=ERROR_RESPONSES)
async def submit_feedback(payload: FeedbackSubmitRequest) -> FeedbackSubmitResponse:
    feedback_id = tracker.save_feedback(
        stars=payload.stars,
        feedback=payload.feedback,
        conversation_id=payload.conversation_id,
        trigger=payload.trigger,
        feedback_category=payload.feedback_category,
    )
    stats = tracker.get_statistics(limit=5)
    resolved_category = tracker.classify_feedback_category(payload.feedback, payload.feedback_category)
    return FeedbackSubmitResponse(
        feedback_id=feedback_id,
        conversation_id=payload.conversation_id,
        feedback_count=stats["satisfaction_count"],
        avg_stars=stats["satisfaction_avg"],
        feedback_category=resolved_category,
    )


@app.get("/api/admin/dashboard", response_model=AdminDashboardResponse, responses=ERROR_RESPONSES)
async def admin_dashboard(limit: int = 12) -> AdminDashboardResponse:
    safe_limit = max(5, min(limit, 50))
    return AdminDashboardResponse(**tracker.get_admin_overview(recent_limit=safe_limit))


@app.get("/{full_path:path}", include_in_schema=False)
async def frontend_spa_fallback(full_path: str) -> FileResponse:
    candidate = FRONTEND_DIST_DIR / full_path
    if candidate.is_file():
        return FileResponse(candidate)
    if FRONTEND_INDEX_FILE.exists():
        return FileResponse(FRONTEND_INDEX_FILE)
    raise HTTPException(
        status_code=404,
        detail={"code": "frontend_not_built", "message": "Frontend build output not found."},
    )
