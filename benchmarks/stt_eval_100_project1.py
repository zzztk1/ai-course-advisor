from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path


PROFILE_CONFIG = {
    "clean_standard": {
        "label": "标准普通话-干净环境",
        "voice": "zh-CN-XiaoyiNeural",
        "transform": "none",
    },
    "noise_white": {
        "label": "标准普通话-白噪声环境",
        "voice": "zh-CN-XiaoyiNeural",
        "transform": "noise",
    },
    "device_phone": {
        "label": "标准普通话-手机通话音质",
        "voice": "zh-CN-XiaoyiNeural",
        "transform": "phone",
    },
    "accent_liaoning": {
        "label": "东北口音-辽宁音色",
        "voice": "zh-CN-liaoning-XiaobeiNeural",
        "transform": "none",
    },
}


def _normalize_compare_text(text: str) -> str:
    return (
        (text or "")
        .replace("，", "")
        .replace("。", "")
        .replace("？", "")
        .replace("！", "")
        .replace(",", "")
        .replace("?", "")
        .replace("!", "")
        .replace(" ", "")
        .strip()
    )


def _run_ffmpeg(args: list[str]) -> None:
    subprocess.run(args, check=True, capture_output=True)


def _probe_duration_seconds(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return max(float(result.stdout.strip() or "0"), 0.1)


def _convert_to_wav(input_path: Path, output_path: Path) -> None:
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(output_path),
        ]
    )


def _apply_noise(input_path: Path, output_path: Path) -> None:
    duration = _probe_duration_seconds(input_path)
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-f",
            "lavfi",
            "-i",
            f"anoisesrc=color=white:duration={duration}:sample_rate=16000:amplitude=0.015",
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.22",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(output_path),
        ]
    )


def _apply_phone_filter(input_path: Path, output_path: Path) -> None:
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-af",
            "highpass=f=300,lowpass=f=3400",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(output_path),
        ]
    )


def _prepare_eval_audio(mp3_path: Path, eval_wav: Path, transform: str) -> None:
    base_wav = eval_wav.with_name(f"{eval_wav.stem}_base.wav")
    _convert_to_wav(mp3_path, base_wav)
    if transform == "noise":
        _apply_noise(base_wav, eval_wav)
    elif transform == "phone":
        _apply_phone_filter(base_wav, eval_wav)
    else:
        shutil.copyfile(base_wav, eval_wav)


def _build_summary(rows: list[dict[str, object]], key: str) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)

    summary: list[dict[str, object]] = []
    for group_key, items in sorted(grouped.items()):
        total = len(items)
        exact_hits = sum(1 for item in items if item["exact_hit"])
        keyword_hits = sum(1 for item in items if item["keyword_hit"])
        summary.append(
            {
                key: group_key,
                "total_cases": total,
                "exact_hit_rate": round((exact_hits / total * 100) if total else 0.0, 2),
                "keyword_hit_rate": round((keyword_hits / total * 100) if total else 0.0, 2),
            }
        )
    return summary


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from app.voice import VoiceHandler  # pylint: disable=import-error

    cases_path = project_root / "eval" / "stt_eval_cases_100.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    voice_handler = VoiceHandler()
    temp_dir = Path(tempfile.mkdtemp(prefix="project1_stt_eval_100_"))

    results: list[dict[str, object]] = []
    badcases: list[dict[str, object]] = []

    try:
        for case in cases:
            profile_id = str(case["audio_profile"])
            profile = PROFILE_CONFIG[profile_id]
            mp3_path_str = voice_handler.text_to_speech(str(case["text"]), voice=profile["voice"])
            if not mp3_path_str:
                raise RuntimeError(f"TTS generation failed for {case['id']}")

            source_mp3 = Path(mp3_path_str)
            preserved_mp3 = temp_dir / f"{case['id']}.mp3"
            shutil.copyfile(source_mp3, preserved_mp3)
            eval_wav = temp_dir / f"{case['id']}_eval.wav"
            _prepare_eval_audio(
                mp3_path=preserved_mp3,
                eval_wav=eval_wav,
                transform=str(profile["transform"]),
            )

            raw_text = voice_handler.transcribe_raw(str(eval_wav)) or ""
            normalized_text = voice_handler.normalize_transcript(raw_text)
            expected_text = str(case["text"])
            expected_keywords = [str(item) for item in case.get("expected_keywords", [])]

            exact_hit = _normalize_compare_text(normalized_text) == _normalize_compare_text(expected_text)
            keyword_hit = all(keyword in normalized_text for keyword in expected_keywords)

            row = {
                "id": case["id"],
                "category": case["category"],
                "audio_profile": profile_id,
                "audio_profile_label": profile["label"],
                "expected_intent": case.get("expected_intent"),
                "expected_text": expected_text,
                "expected_keywords": expected_keywords,
                "raw_text": raw_text,
                "normalized_text": normalized_text,
                "exact_hit": exact_hit,
                "keyword_hit": keyword_hit,
            }
            results.append(row)
            if not exact_hit or not keyword_hit:
                badcases.append(row)

        total = len(results)
        exact_hits = sum(1 for row in results if row["exact_hit"])
        keyword_hits = sum(1 for row in results if row["keyword_hit"])
        output = {
            "project": "ai-customer-service",
            "generated_at": datetime.now().isoformat(),
            "dataset": "stt_eval_cases_100.json",
            "total_cases": total,
            "exact_hit_rate": round((exact_hits / total * 100) if total else 0.0, 2),
            "keyword_hit_rate": round((keyword_hits / total * 100) if total else 0.0, 2),
            "category_summary": _build_summary(results, "category"),
            "audio_profile_summary": _build_summary(results, "audio_profile"),
            "badcase_count": len(badcases),
            "badcases_preview": badcases[:20],
            "results": results,
        }
        output_path = project_root / "benchmarks" / "stt_eval_100_2026-04-08.json"
        output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(output, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
