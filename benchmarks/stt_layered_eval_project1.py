from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path


LAYERS = [
    {
        "id": "clean_standard",
        "label": "标准普通话-干净环境",
        "voice": "zh-CN-XiaoyiNeural",
        "transform": "none",
    },
    {
        "id": "noise_white",
        "label": "标准普通话-白噪声环境",
        "voice": "zh-CN-XiaoyiNeural",
        "transform": "noise",
    },
    {
        "id": "device_phone",
        "label": "标准普通话-手机通话音质",
        "voice": "zh-CN-XiaoyiNeural",
        "transform": "phone",
    },
    {
        "id": "accent_liaoning",
        "label": "东北口音-辽宁方言音色",
        "voice": "zh-CN-liaoning-XiaobeiNeural",
        "transform": "none",
    },
]


def _normalize_compare_text(text: str) -> str:
    return (
        (text or "")
        .replace("，", ",")
        .replace("？", "?")
        .replace("。", "")
        .replace(",", "")
        .replace("?", "")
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


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from app.voice import VoiceHandler  # pylint: disable=import-error

    voice_handler = VoiceHandler()
    cases = json.loads((project_root / "eval" / "stt_eval_cases.json").read_text(encoding="utf-8"))
    temp_dir = Path(tempfile.mkdtemp(prefix="project1_stt_layered_"))

    all_results: list[dict[str, object]] = []
    layer_summaries: list[dict[str, object]] = []

    try:
        for layer in LAYERS:
            layer_results: list[dict[str, object]] = []
            available = True
            keyword_hits = 0
            exact_hits = 0

            for case in cases:
                try:
                    mp3_path_str = voice_handler.text_to_speech(case["text"], voice=layer["voice"])
                    if not mp3_path_str:
                        raise RuntimeError("TTS generation returned no file path.")

                    source_mp3 = Path(mp3_path_str)
                    preserved_mp3 = temp_dir / f"{layer['id']}_{case['id']}.mp3"
                    shutil.copyfile(source_mp3, preserved_mp3)

                    base_wav = temp_dir / f"{layer['id']}_{case['id']}_base.wav"
                    eval_wav = temp_dir / f"{layer['id']}_{case['id']}_eval.wav"
                    _convert_to_wav(preserved_mp3, base_wav)

                    if layer["transform"] == "noise":
                        _apply_noise(base_wav, eval_wav)
                    elif layer["transform"] == "phone":
                        _apply_phone_filter(base_wav, eval_wav)
                    else:
                        shutil.copyfile(base_wav, eval_wav)

                    raw_text = voice_handler.transcribe_raw(str(eval_wav)) or ""
                    normalized_text = voice_handler.normalize_transcript(raw_text)
                    keyword_hit = all(keyword in normalized_text for keyword in case["expected_keywords"])
                    exact_hit = _normalize_compare_text(normalized_text) == _normalize_compare_text(case["text"])

                    keyword_hits += 1 if keyword_hit else 0
                    exact_hits += 1 if exact_hit else 0

                    record = {
                        "layer_id": layer["id"],
                        "layer_label": layer["label"],
                        "case_id": case["id"],
                        "expected_text": case["text"],
                        "normalized_text": normalized_text,
                        "keyword_hit": keyword_hit,
                        "exact_hit": exact_hit,
                    }
                    layer_results.append(record)
                    all_results.append(record)
                except Exception as error:  # pragma: no cover - benchmark defensive path
                    available = False
                    record = {
                        "layer_id": layer["id"],
                        "layer_label": layer["label"],
                        "case_id": case["id"],
                        "error": str(error),
                        "keyword_hit": False,
                        "exact_hit": False,
                    }
                    layer_results.append(record)
                    all_results.append(record)
                    break

            total = len(cases) if available else len(layer_results)
            layer_summaries.append(
                {
                    "layer_id": layer["id"],
                    "layer_label": layer["label"],
                    "available": available,
                    "keyword_hit_rate": round((keyword_hits / total * 100) if total else 0.0, 2),
                    "exact_hit_rate": round((exact_hits / total * 100) if total else 0.0, 2),
                }
            )

        output = {
            "project": "ai-customer-service",
            "generated_at": datetime.now().isoformat(),
            "layers": layer_summaries,
            "results": all_results,
        }

        output_path = project_root / "benchmarks" / "stt_layered_eval_2026-04-08.json"
        output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(output, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
