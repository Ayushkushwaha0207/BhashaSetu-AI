"""Zero-PII before-and-after pilot study analyzer reading evaluation/pilot_results.csv."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _compute_group_metrics(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        return {
            "studentCount": 0,
            "meanBaselineScorePct": 0.0,
            "meanInterventionScorePct": 0.0,
            "absoluteScoreGainPts": 0.0,
            "relativeComprehensionGainPct": 0.0,
            "medianBaselineTimeMin": 0.0,
            "medianInterventionTimeMin": 0.0,
            "timeReductionPct": 0.0,
            "meanEnglishRubricBefore": 0.0,
            "meanEnglishRubricAfter": 0.0,
            "englishRubricGain": 0.0,
        }

    baseline_scores = [float(r["baseline_score_pct"]) for r in rows]
    intervention_scores = [float(r["intervention_score_pct"]) for r in rows]
    baseline_times = [float(r["baseline_time_min"]) for r in rows]
    intervention_times = [float(r["intervention_time_min"]) for r in rows]
    rubric_before = [float(r["english_rubric_before_5"]) for r in rows]
    rubric_after = [float(r["english_rubric_after_5"]) for r in rows]

    mean_base = round(statistics.mean(baseline_scores), 2)
    mean_int = round(statistics.mean(intervention_scores), 2)
    abs_gain = round(mean_int - mean_base, 2)
    rel_gain = (
        round(((mean_int - mean_base) / mean_base) * 100, 2)
        if mean_base > 0
        else 0.0
    )

    med_base_t = round(statistics.median(baseline_times), 2)
    med_int_t = round(statistics.median(intervention_times), 2)
    time_red = (
        round(((med_base_t - med_int_t) / med_base_t) * 100, 2)
        if med_base_t > 0
        else 0.0
    )

    mean_rub_before = round(statistics.mean(rubric_before), 2)
    mean_rub_after = round(statistics.mean(rubric_after), 2)
    rub_gain = round(mean_rub_after - mean_rub_before, 2)

    return {
        "studentCount": len(rows),
        "meanBaselineScorePct": mean_base,
        "meanInterventionScorePct": mean_int,
        "absoluteScoreGainPts": abs_gain,
        "relativeComprehensionGainPct": rel_gain,
        "medianBaselineTimeMin": med_base_t,
        "medianInterventionTimeMin": med_int_t,
        "timeReductionPct": time_red,
        "meanEnglishRubricBefore": mean_rub_before,
        "meanEnglishRubricAfter": mean_rub_after,
        "englishRubricGain": rub_gain,
    }


def analyze_pilot_csv(csv_path: Path) -> dict[str, Any]:
    """Compute honest aggregated before-and-after pilot metrics from ``pilot_results.csv``."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Pilot CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [
            row
            for row in reader
            if row and any(str(v or "").strip() for v in row.values())
        ]

    if not rows:
        base = _compute_group_metrics([])
        base["bySubject"] = {}
        base["message"] = "No pilot rows recorded yet"
        return base

    by_subject_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        subject = (row.get("subject") or "Unknown").strip()
        by_subject_rows[subject].append(row)

    summary = _compute_group_metrics(rows)
    summary["bySubject"] = {
        subject: _compute_group_metrics(sub_rows)
        for subject, sub_rows in sorted(by_subject_rows.items())
    }
    return summary


def format_pilot_markdown(summary: dict[str, Any]) -> str:
    """Render aggregated pilot study metrics as a Markdown summary table."""
    if summary.get("studentCount", 0) == 0:
        return "No pilot rows recorded yet in pilot_results.csv."

    lines = [
        "### BhashaSetu AI Pilot Study Summary",
        "",
        "| Cohort | N | Baseline Score | BhashaSetu Score | Relative Gain | Median Time (Base -> Int) | Time Reduction | English Rubric (/5) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **Overall** | {summary['studentCount']} | "
            f"{summary['meanBaselineScorePct']:.1f}% | "
            f"{summary['meanInterventionScorePct']:.1f}% | "
            f"+{summary['relativeComprehensionGainPct']:.1f}% | "
            f"{summary['medianBaselineTimeMin']:.1f} -> {summary['medianInterventionTimeMin']:.1f} min | "
            f"{summary['timeReductionPct']:.1f}% | "
            f"{summary['meanEnglishRubricBefore']:.2f} -> {summary['meanEnglishRubricAfter']:.2f} "
            f"(+{summary['englishRubricGain']:.2f}) |"
        ),
    ]
    for subject, sub in sorted(summary.get("bySubject", {}).items()):
        lines.append(
            f"| {subject} | {sub['studentCount']} | "
            f"{sub['meanBaselineScorePct']:.1f}% | "
            f"{sub['meanInterventionScorePct']:.1f}% | "
            f"+{sub['relativeComprehensionGainPct']:.1f}% | "
            f"{sub['medianBaselineTimeMin']:.1f} -> {sub['medianInterventionTimeMin']:.1f} min | "
            f"{sub['timeReductionPct']:.1f}% | "
            f"{sub['meanEnglishRubricBefore']:.2f} -> {sub['meanEnglishRubricAfter']:.2f} "
            f"(+{sub['englishRubricGain']:.2f}) |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    default_csv = Path(__file__).resolve().parent / "pilot_results.csv"
    parser = argparse.ArgumentParser(
        description="Analyze before-and-after pilot study results from pilot_results.csv."
    )
    parser.add_argument(
        "--csv",
        default=str(default_csv),
        help="Path to pilot_results.csv (default: evaluation/pilot_results.csv).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path to save aggregated JSON metrics.",
    )
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        print(f"ERROR: Pilot CSV not found: {csv_path}", file=sys.stderr)
        return 1

    summary = analyze_pilot_csv(csv_path)
    print(format_pilot_markdown(summary))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved pilot summary JSON to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
