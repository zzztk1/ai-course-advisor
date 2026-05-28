from __future__ import annotations

import json
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path


def _normalize_compare_text(text: str) -> str:
    return re.sub(r"[，。！？、,.!?\s]", "", text or "")


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from app.voice import VoiceHandler  # pylint: disable=import-error

    voice_handler = VoiceHandler()
    cases = json.loads((project_root / "eval" / "stt_eval_cases.json").read_text(encoding="utf-8"))
    temp_dir = Path(tempfile.gettempdir())

    raw_keyword_hits = 0
    normalized_keyword_hits = 0
    raw_exact_hits = 0
    normalized_exact_hits = 0
    results: list[dict[str, object]] = []

    for case in cases:
        audio_path = voice_handler.text_to_speech(case["text"])
        if not audio_path:
            raise RuntimeError("TTS generation failed during STT evaluation.")

        raw_text = voice_handler.transcribe_raw(audio_path) or ""
        normalized_text = voice_handler.normalize_transcript(raw_text)
        expected_text = str(case["text"])
        expected_keywords = case.get("expected_keywords", [])

        raw_exact = _normalize_compare_text(raw_text) == _normalize_compare_text(expected_text)
        normalized_exact = _normalize_compare_text(normalized_text) == _normalize_compare_text(expected_text)
        raw_keyword = all(keyword in raw_text for keyword in expected_keywords)
        normalized_keyword = all(keyword in normalized_text for keyword in expected_keywords)

        raw_exact_hits += 1 if raw_exact else 0
        normalized_exact_hits += 1 if normalized_exact else 0
        raw_keyword_hits += 1 if raw_keyword else 0
        normalized_keyword_hits += 1 if normalized_keyword else 0

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected_text": expected_text,
                "raw_text": raw_text,
                "normalized_text": normalized_text,
                "raw_exact_hit": raw_exact,
                "normalized_exact_hit": normalized_exact,
                "raw_keyword_hit": raw_keyword,
                "normalized_keyword_hit": normalized_keyword,
            }
        )

        try:
            temp_audio = Path(audio_path)
            if temp_audio.exists() and temp_audio.parent == temp_dir:
                temp_audio.unlink()
        except OSError:
            pass

    total = len(cases)
    summary = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "total_cases": total,
        "raw_exact_hit_rate": round((raw_exact_hits / total * 100) if total else 0.0, 2),
        "normalized_exact_hit_rate": round((normalized_exact_hits / total * 100) if total else 0.0, 2),
        "raw_keyword_hit_rate": round((raw_keyword_hits / total * 100) if total else 0.0, 2),
        "normalized_keyword_hit_rate": round((normalized_keyword_hits / total * 100) if total else 0.0, 2),
        "results": results,
    }

    output_path = project_root / "benchmarks" / "stt_eval_2026-04-08.json"
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
