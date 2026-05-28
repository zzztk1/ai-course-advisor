from __future__ import annotations

import argparse
import json
from pathlib import Path

from prompt_pilot_utils import (
    PROJECT_ROOT,
    export_jsonl,
    infer_prompt_version,
    load_json,
    load_prompt_text,
    save_json,
)


GOOD_LABELS = {"good", "pass", "通过", "accept"}
BAD_LABELS = {"bad", "fail", "不通过", "reject"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Prompt Pilot evaluation results into finetuning JSONL and badcase JSON."
    )
    parser.add_argument("--result-file", required=True, help="Prompt eval result JSON path.")
    parser.add_argument("--prompt-file", required=True, help="Prompt file used for the result.")
    parser.add_argument(
        "--min-score",
        type=float,
        default=4.0,
        help="Minimum final score to export as training data when no human label is provided.",
    )
    parser.add_argument("--output-file", default=None, help="Optional JSONL output path.")
    parser.add_argument("--badcase-output", default=None, help="Optional badcase JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_path = Path(args.result_file).resolve()
    prompt_path = Path(args.prompt_file).resolve()

    result_data = load_json(result_path)
    prompt_text = load_prompt_text(prompt_path)
    prompt_version = infer_prompt_version(prompt_path)

    training_rows: list[dict] = []
    badcases: list[dict] = []

    for item in result_data["results"]:
        human_label = (item.get("human_label") or "").strip().lower()
        include_good = human_label in GOOD_LABELS or item["final_score"] >= args.min_score
        include_bad = human_label in BAD_LABELS or item["final_score"] < args.min_score

        if include_good:
            training_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": prompt_text},
                        {"role": "user", "content": item["query"]},
                        {"role": "assistant", "content": item["answer"]},
                    ],
                    "metadata": {
                        "case_id": item["id"],
                        "category": item["category"],
                        "prompt_version": prompt_version,
                        "score": item["final_score"],
                    },
                }
            )

        if include_bad:
            badcases.append(
                {
                    "case_id": item["id"],
                    "category": item["category"],
                    "query": item["query"],
                    "bad_answer": item["answer"],
                    "recommended_action": item["recommended_action"],
                    "fallback_reason": item.get("fallback_reason"),
                    "score": item["final_score"],
                    "human_label": item.get("human_label"),
                    "review_notes": item.get("review_notes"),
                    "prompt_version": prompt_version,
                }
            )

    if args.output_file:
        output_path = Path(args.output_file).resolve()
    else:
        output_path = PROJECT_ROOT / "export" / f"finetune_data_{prompt_version}.jsonl"
    if args.badcase_output:
        badcase_path = Path(args.badcase_output).resolve()
    else:
        badcase_path = PROJECT_ROOT / "badcases" / f"prompt_badcases_{prompt_version}.json"

    export_jsonl(output_path, training_rows)
    save_json(badcase_path, {"prompt_version": prompt_version, "badcases": badcases})

    print(
        json.dumps(
            {
                "training_rows": len(training_rows),
                "badcases": len(badcases),
                "output_file": str(output_path),
                "badcase_output": str(badcase_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
