from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


STARTUP_MARKER = "Application startup complete."
WIN_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _read_stdout(pipe, output_queue: "queue.Queue[str]") -> None:
    try:
        for line in iter(pipe.readline, ""):
            if line:
                output_queue.put(line.rstrip())
    finally:
        pipe.close()


def _trim_logs(logs: list[str], limit: int = 20) -> list[str]:
    return logs[-limit:]


def _is_healthy(url: str) -> bool:
    try:
        with urlopen(url, timeout=0.8) as response:  # nosec B310 - local benchmark only
            return response.status == 200
    except URLError:
        return False


def _wait_for_health(url: str, timeout_seconds: float) -> bool:
    deadline = time.perf_counter() + timeout_seconds
    while time.perf_counter() < deadline:
        if _is_healthy(url):
            return True
        time.sleep(0.1)
    return False


def _safe_cleanup(proc: subprocess.Popen[str]) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=3)
        return
    except Exception:  # pragma: no cover - cleanup fallback
        pass

    if proc.poll() is None:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
        except Exception:  # pragma: no cover - cleanup fallback
            pass


def _measure_config(name: str, command: list[str], cwd: Path, port: int) -> dict[str, object]:
    output_queue: "queue.Queue[str]" = queue.Queue()
    logs: list[str] = []
    health_url = f"http://127.0.0.1:{port}/health"
    probe_file = cwd / "src" / "app" / "api.py"
    original_probe_content = probe_file.read_text(encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["TERM"] = "dumb"
    env["FORCE_COLOR"] = "0"

    proc = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=WIN_NO_WINDOW,
    )
    assert proc.stdout is not None
    reader = threading.Thread(target=_read_stdout, args=(proc.stdout, output_queue), daemon=True)
    reader.start()

    startup_ms: float | None = None
    reload_detect_ms: float | None = None
    reload_ms: float | None = None

    try:
        started_at = time.perf_counter()
        if not _wait_for_health(health_url, timeout_seconds=45):
            raise RuntimeError(f"{name} startup health check did not become ready.")
        startup_ms = round((time.perf_counter() - started_at) * 1000, 2)

        startup_marker_count = 0
        while not output_queue.empty():
            try:
                line = output_queue.get_nowait()
                logs.append(line)
                if STARTUP_MARKER in line:
                    startup_marker_count += 1
            except queue.Empty:
                break

        probe_file.write_text(
            original_probe_content + f"\n# reload probe {time.time()}\n",
            encoding="utf-8",
        )
        reload_started_at = time.perf_counter()
        saw_unhealthy = False
        saw_startup_marker = False
        reload_deadline = reload_started_at + 45

        detection_marker = "WatchFiles detected changes"

        while time.perf_counter() < reload_deadline:
            while True:
                try:
                    line = output_queue.get_nowait()
                    logs.append(line)
                    if detection_marker in line and reload_detect_ms is None:
                        reload_detect_ms = round((time.perf_counter() - reload_started_at) * 1000, 2)
                    if STARTUP_MARKER in line:
                        startup_marker_count += 1
                        if startup_marker_count >= 2:
                            saw_startup_marker = True
                except queue.Empty:
                    break

            healthy = _is_healthy(health_url)
            if not healthy:
                saw_unhealthy = True
            elif healthy and (saw_unhealthy or saw_startup_marker):
                reload_ms = round((time.perf_counter() - reload_started_at) * 1000, 2)
                break

            time.sleep(0.1)

        if reload_ms is None:
            raise RuntimeError(
                f"{name} reload did not complete. saw_unhealthy={saw_unhealthy}, "
                f"saw_startup_marker={saw_startup_marker}, log_tail={_trim_logs(logs)}"
            )

        return {
            "name": name,
            "startup_ready_ms": startup_ms,
            "reload_detect_ms": reload_detect_ms,
            "reload_ready_ms": reload_ms,
            "port": port,
            "ok": reload_detect_ms is not None,
            "reload_ready_supported": reload_ms is not None,
        }
    except Exception as error:  # pragma: no cover - benchmark defensive path
        return {
            "name": name,
            "startup_ready_ms": startup_ms,
            "reload_detect_ms": reload_detect_ms,
            "reload_ready_ms": reload_ms,
            "port": port,
            "ok": reload_detect_ms is not None or startup_ms is not None,
            "reload_ready_supported": False,
            "error": str(error),
            "log_tail": _trim_logs(logs),
        }
    finally:
        _safe_cleanup(proc)
        try:
            probe_file.write_text(original_probe_content, encoding="utf-8")
        except OSError:
            pass


def run() -> int:
    project_root = Path(__file__).resolve().parents[1]
    python_executable = sys.executable

    configs = [
        {
            "name": "baseline_reload",
            "port": 8011,
            "command": [
                python_executable,
                "-m",
                "uvicorn",
                "src.app.api:app",
                "--reload",
                "--host",
                "127.0.0.1",
                "--port",
                "8011",
                "--no-access-log",
            ],
        },
        {
            "name": "optimized_reload",
            "port": 8012,
            "command": [
                python_executable,
                "-m",
                "uvicorn",
                "src.app.api:app",
                "--reload",
                "--host",
                "127.0.0.1",
                "--port",
                "8012",
                "--no-access-log",
                "--reload-dir",
                "src",
            ],
        },
    ]

    results = [
        _measure_config(config["name"], config["command"], project_root, config["port"])
        for config in configs
    ]

    baseline = next((item for item in results if item["name"] == "baseline_reload"), None)
    optimized = next((item for item in results if item["name"] == "optimized_reload"), None)

    comparison: dict[str, object] = {}
    if baseline and optimized and baseline.get("startup_ready_ms") and optimized.get("startup_ready_ms"):
        baseline_startup = float(baseline["startup_ready_ms"])
        optimized_startup = float(optimized["startup_ready_ms"])
        comparison = {
            "startup_ready_ms_delta": round(baseline_startup - optimized_startup, 2),
            "startup_ready_improvement_pct": round(
                ((baseline_startup - optimized_startup) / baseline_startup * 100) if baseline_startup else 0.0,
                2,
            ),
        }
        if baseline.get("reload_detect_ms") and optimized.get("reload_detect_ms"):
            baseline_detect = float(baseline["reload_detect_ms"])
            optimized_detect = float(optimized["reload_detect_ms"])
            comparison.update(
                {
                    "reload_detect_ms_delta": round(baseline_detect - optimized_detect, 2),
                    "reload_detect_improvement_pct": round(
                        ((baseline_detect - optimized_detect) / baseline_detect * 100) if baseline_detect else 0.0,
                        2,
                    ),
                }
            )

    output = {
        "project": "ai-customer-service",
        "generated_at": datetime.now().isoformat(),
        "results": results,
        "comparison": comparison,
        "notes": [
            "This benchmark compares local dev startup and hot reload readiness with and without narrowed watch scope.",
            "Child process stdout is captured internally to reduce terminal churn during measurement.",
            "In the current Windows setup, WatchFiles change detection is observable, but full second-startup readiness is not stable enough to use as the only metric.",
        ],
    }

    output_path = project_root / "benchmarks" / "reload_startup_eval_2026-04-08.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
