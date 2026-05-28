from __future__ import annotations

import json
import mimetypes
import subprocess
import tempfile
import time
import wave
from pathlib import Path

from fastapi.testclient import TestClient


def _create_silent_wav(path: Path, duration_seconds: float = 1.0, sample_rate: int = 16000) -> None:
    frames = int(duration_seconds * sample_rate)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frames)


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "src"
    import sys

    sys.path.insert(0, str(src_dir))
    from app.api import app, rag_service, voice_handler  # pylint: disable=import-error

    result: dict[str, object] = {
        "project": "ai-customer-service",
        "checks": {},
        "limitations": [],
    }

    whisper_ok = bool(voice_handler._load_whisper())  # pylint: disable=protected-access
    result["checks"]["whisper_dependency"] = {"ok": whisper_ok}
    if not whisper_ok:
        result["limitations"].append("Whisper is unavailable, STT falls back to placeholder transcript.")

    synth_text = "你好，我想咨询初二数学课程怎么安排。"
    tts_path = voice_handler.text_to_speech(synth_text)
    tts_ok = bool(tts_path and Path(tts_path).exists())
    result["checks"]["tts_generation"] = {"ok": tts_ok, "audio_path": tts_path}
    if not tts_ok:
        result["limitations"].append("Edge-TTS generation failed; fallback audio file is used for validation.")

    if tts_ok:
        source_audio = Path(tts_path)
    else:
        fallback_audio = Path(tempfile.gettempdir()) / "project1_voice_validation_silent.wav"
        _create_silent_wav(fallback_audio)
        source_audio = fallback_audio

    upload_audio = source_audio
    upload_cleanup: Path | None = None
    if source_audio.suffix.lower() != ".wav":
        upload_cleanup = Path(tempfile.gettempdir()) / "project1_voice_validation_upload.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(source_audio),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(upload_cleanup),
            ],
            check=True,
            capture_output=True,
        )
        upload_audio = upload_cleanup

    service_response = rag_service.voice_session(
        audio_path=str(source_audio),
        voice_handler=voice_handler,
        conversation_id=None,
        generate_audio=False,
    )
    service_ok = bool(service_response.conversation_id and service_response.retrieval_trace_id)
    result["checks"]["service_voice_session"] = {
        "ok": service_ok,
        "conversation_id": service_response.conversation_id,
        "trace_id": service_response.retrieval_trace_id,
        "response_time_ms": service_response.response_time_ms,
        "timing_breakdown": service_response.timing_breakdown,
        "transcript_preview": (service_response.transcript or "")[:80],
        "fallback_reason": service_response.fallback_reason,
        "recommended_action": service_response.recommended_action,
        "audio_output_path": service_response.audio_output_path,
    }

    client = TestClient(app)
    upload_mime = mimetypes.guess_type(upload_audio.name)[0] or "application/octet-stream"
    with open(upload_audio, "rb") as audio_stream:
        api_started_at = time.perf_counter()
        api_response = client.post(
            "/api/voice-session",
            files={"audio": (upload_audio.name, audio_stream, upload_mime)},
            data={"generate_audio": "false"},
        )
        api_elapsed_ms = round((time.perf_counter() - api_started_at) * 1000, 2)

    api_ok = api_response.status_code == 200
    api_payload = api_response.json() if api_ok else {}
    result["checks"]["api_voice_session"] = {
        "ok": api_ok,
        "status_code": api_response.status_code,
        "response_time_ms": api_payload.get("response_time_ms"),
        "api_elapsed_ms": api_elapsed_ms,
        "timing_breakdown": api_payload.get("timing_breakdown"),
        "fallback_reason": api_payload.get("fallback_reason"),
        "recommended_action": api_payload.get("recommended_action"),
        "has_trace_id": bool(api_payload.get("retrieval_trace_id")),
        "audio_output_path": api_payload.get("audio_output_path"),
        "has_audio_output": bool(api_payload.get("audio_output_path")),
        "transcript_preview": str(api_payload.get("transcript", ""))[:80],
    }

    tts_endpoint_ok = False
    audio_stream_ok = False
    if api_ok and api_payload.get("answer"):
        tts_started_at = time.perf_counter()
        tts_response = client.post(
            "/api/text-to-speech",
            json={"text": api_payload.get("answer")},
        )
        tts_elapsed_ms = round((time.perf_counter() - tts_started_at) * 1000, 2)
        tts_payload = tts_response.json() if tts_response.status_code == 200 else {}
        tts_endpoint_ok = tts_response.status_code == 200 and bool(tts_payload.get("audio_output_path"))
        result["checks"]["tts_endpoint"] = {
            "ok": tts_endpoint_ok,
            "status_code": tts_response.status_code,
            "response_time_ms": tts_payload.get("response_time_ms"),
            "api_elapsed_ms": tts_elapsed_ms,
            "audio_output_path": tts_payload.get("audio_output_path"),
        }

        if tts_endpoint_ok:
            audio_stream_response = client.get(
                "/api/audio",
                params={"path": tts_payload.get("audio_output_path")},
            )
            audio_stream_ok = (
                audio_stream_response.status_code == 200
                and bool(audio_stream_response.content)
                and str(audio_stream_response.headers.get("content-type", "")).startswith("audio/")
            )
            result["checks"]["audio_stream_endpoint"] = {
                "ok": audio_stream_ok,
                "status_code": audio_stream_response.status_code,
                "content_type": audio_stream_response.headers.get("content-type"),
                "content_length": len(audio_stream_response.content),
            }
        else:
            result["checks"]["audio_stream_endpoint"] = {
                "ok": False,
                "status_code": None,
                "content_type": None,
                "content_length": 0,
            }
    else:
        result["checks"]["tts_endpoint"] = {
            "ok": False,
            "status_code": None,
            "response_time_ms": None,
            "api_elapsed_ms": None,
            "audio_output_path": None,
        }
        result["checks"]["audio_stream_endpoint"] = {
            "ok": False,
            "status_code": None,
            "content_type": None,
            "content_length": 0,
        }
        result["limitations"].append("TTS endpoint was not tested because voice-session returned no answer.")

    transcript_non_empty = bool(str(api_payload.get("transcript", "")).strip())
    if api_ok and transcript_non_empty:
        current_level = "enhanced_turn_based_voice_dialog_available"
    elif api_ok:
        current_level = "voice_chain_available_with_stt_limitations"
        result["limitations"].append("Voice API works, but transcript quality is limited in current runtime.")
    else:
        current_level = "voice_chain_not_ready"
        result["limitations"].append("Voice API check failed.")

    result["current_voice_level"] = current_level
    result["overall_ok"] = all(check.get("ok") for check in result["checks"].values())
    result["notes"] = [
        "Current implementation is turn-based voice dialog, not full-duplex streaming RTC.",
        "Voice first-response latency now measures transcript plus text answer first.",
        "Audio playback is generated by a separate TTS endpoint to reduce main interaction blocking time.",
    ]

    output_path = project_root / "benchmarks" / "voice_validation_2026-04-08.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if upload_cleanup and upload_cleanup.exists():
        try:
            upload_cleanup.unlink()
        except OSError:
            pass
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
