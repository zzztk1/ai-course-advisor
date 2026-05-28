from __future__ import annotations

import argparse
from pathlib import Path

from prompt_pilot_utils import PROJECT_ROOT, append_suffix, run_prompt_eval, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Prompt Pilot evaluation for one prompt version.")
    parser.add_argument(
        "--prompt-file",
        required=True,
        help="Prompt file path, e.g. prompts/project1_system_prompt_v1_aligned.md",
    )
    parser.add_argument(
        "--eval-file",
        default=str(PROJECT_ROOT / "eval" / "conversation_eval_cases.json"),
        help="Evaluation dataset path.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional output JSON path. Defaults to results/eval_<prompt_version>.json",
    )
    parser.add_argument(
        "--judge-mode",
        choices=["auto", "heuristic"],
        default="auto",
        help="Use auto to enable LLM-as-Judge when API credentials exist, otherwise fallback to heuristic.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional case limit for quick dry runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt_path = Path(args.prompt_file).resolve()
    eval_path = Path(args.eval_file).resolve()

    evaluation = run_prompt_eval(
        prompt_path=prompt_path,
        eval_path=eval_path,
        judge_mode=args.judge_mode,
        limit=args.limit,
    )

    if args.output_file:
        output_path = Path(args.output_file).resolve()
    else:
        output_path = PROJECT_ROOT / "results" / f"eval_{evaluation['prompt_version']}.json"
    save_json(output_path, evaluation)

    summary = evaluation["summary"]
    print(f"Saved: {output_path}")
    print(
        " | ".join(
            [
                f"prompt={evaluation['prompt_version']}",
                f"cases={summary['total_cases']}",
                f"avg_score={summary['avg_final_score']}",
                f"pass_rate={summary['pass_rate']}%",
                f"judge_mode={evaluation['judge_mode']}",
            ]
        )
    )


if __name__ == "__main__":
    main()
