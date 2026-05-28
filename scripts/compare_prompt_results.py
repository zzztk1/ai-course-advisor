from __future__ import annotations

import argparse
from pathlib import Path

from prompt_pilot_utils import PROJECT_ROOT, save_text

import json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two Prompt Pilot evaluation result files.")
    parser.add_argument("--baseline", required=True, help="Baseline eval JSON path.")
    parser.add_argument("--candidate", required=True, help="Candidate eval JSON path.")
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional markdown report path. Defaults to results/comparison_<baseline>_vs_<candidate>.md",
    )
    return parser.parse_args()


def load_result(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def render_report(baseline: dict, candidate: dict) -> str:
    base_map = {item["id"]: item for item in baseline["results"]}
    cand_map = {item["id"]: item for item in candidate["results"]}

    improved: list[tuple[str, float]] = []
    regressed: list[tuple[str, float]] = []
    unchanged = 0

    for case_id, cand_item in cand_map.items():
        base_item = base_map.get(case_id)
        if not base_item:
            continue
        delta = round(cand_item["final_score"] - base_item["final_score"], 2)
        if delta > 0:
            improved.append((case_id, delta))
        elif delta < 0:
            regressed.append((case_id, delta))
        else:
            unchanged += 1

    improved.sort(key=lambda item: item[1], reverse=True)
    regressed.sort(key=lambda item: item[1])

    base_summary = baseline["summary"]
    cand_summary = candidate["summary"]

    lines = [
        f"# Prompt Pilot 对比报告：{baseline['prompt_version']} vs {candidate['prompt_version']}",
        "",
        "## 总结",
        "",
        f"- 基线版本：`{baseline['prompt_version']}`",
        f"- 候选版本：`{candidate['prompt_version']}`",
        f"- 平均分变化：`{base_summary['avg_final_score']} -> {cand_summary['avg_final_score']}`",
        f"- 通过率变化：`{base_summary['pass_rate']}% -> {cand_summary['pass_rate']}%`",
        f"- 平均响应时长变化：`{base_summary['avg_response_time_ms']}ms -> {cand_summary['avg_response_time_ms']}ms`",
        "",
        "## 题目变化",
        "",
        f"- 提升题数：`{len(improved)}`",
        f"- 下降题数：`{len(regressed)}`",
        f"- 持平题数：`{unchanged}`",
        "",
        "## Top 提升",
        "",
    ]

    if improved:
        for case_id, delta in improved[:5]:
            lines.append(f"- `{case_id}`：`+{delta}`")
    else:
        lines.append("- 无")

    lines.extend(["", "## Top 回退", ""])
    if regressed:
        for case_id, delta in regressed[:5]:
            lines.append(f"- `{case_id}`：`{delta}`")
    else:
        lines.append("- 无")

    lines.extend(["", "## 分类维度", ""])
    category_keys = set(base_summary.get("category_summary", {}).keys()) | set(
        cand_summary.get("category_summary", {}).keys()
    )
    for category in sorted(category_keys):
        base_bucket = base_summary.get("category_summary", {}).get(category, {})
        cand_bucket = cand_summary.get("category_summary", {}).get(category, {})
        lines.append(
            f"- `{category}`：平均分 `{base_bucket.get('avg_final_score', 0)} -> {cand_bucket.get('avg_final_score', 0)}`，"
            f"通过率 `{base_bucket.get('pass_rate', 0)}% -> {cand_bucket.get('pass_rate', 0)}%`"
        )

    lines.extend(
        [
            "",
            "## 下一步建议",
            "",
            "- 优先复盘回退题和低于 3.5 分的样本，沉淀到 badcase。",
            "- 如果高风险类题目仍不稳定，优先收紧 Prompt 和规则控制。",
            "- 如果信息不完整类题目得分偏低，优先加强澄清式回答。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    baseline_path = Path(args.baseline).resolve()
    candidate_path = Path(args.candidate).resolve()

    baseline = load_result(baseline_path)
    candidate = load_result(candidate_path)
    report = render_report(baseline, candidate)

    if args.output_file:
        output_path = Path(args.output_file).resolve()
    else:
        output_path = (
            PROJECT_ROOT
            / "results"
            / f"comparison_{baseline['prompt_version']}_vs_{candidate['prompt_version']}.md"
        )
    save_text(output_path, report)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
