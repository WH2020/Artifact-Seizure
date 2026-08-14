"""Compare the event-balanced confirmation branch with the frozen baseline."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np


TARGETS = ("tuep::aaaaaoom", "tuep::aaaaaooo", "tuep::aaaaapkm")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_csv(path, rows):
    rows = list(rows)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def _relative_change(baseline, branch):
    return (branch - baseline) / baseline if baseline else None


def _metric_rows(baseline, branch, baseline_training, branch_training):
    paths = (
        ("validation", "event", "detected_events", "validation_detected_events"),
        ("validation", "event", "event_sensitivity", "validation_event_sensitivity"),
        ("validation", "event", "false_alarms_per_hour", "validation_false_alarms_per_hour"),
        ("validation", "event", "alarm_duty_cycle", "validation_alarm_duty_cycle"),
        ("validation", "event", "median_detection_latency_seconds", "validation_median_latency_seconds"),
        ("validation", "window", "f1", "validation_window_f1"),
        ("validation", "window", "precision", "validation_window_precision"),
        ("validation", "window", "sensitivity", "validation_window_sensitivity"),
        ("test", "event", "detected_events", "test_detected_events_diagnostic"),
        ("test", "event", "event_sensitivity", "test_event_sensitivity_diagnostic"),
        ("test", "event", "false_alarms_per_hour", "test_false_alarms_per_hour_diagnostic"),
        ("test", "event", "alarm_duty_cycle", "test_alarm_duty_cycle_diagnostic"),
        ("test", "event", "median_detection_latency_seconds", "test_median_latency_seconds_diagnostic"),
        ("test", "window", "f1", "test_window_f1_diagnostic"),
        ("test", "window", "precision", "test_window_precision_diagnostic"),
        ("test", "window", "sensitivity", "test_window_sensitivity_diagnostic"),
        ("test", "window", "false_positives", "test_window_false_positives_diagnostic"),
    )
    rows = []
    for split, level, field, name in paths:
        old = float(baseline[split][level][field])
        new = float(branch[split][level][field])
        rows.append(
            {
                "metric": name,
                "baseline": old,
                "event_balanced": new,
                "absolute_change": new - old,
                "relative_change": _relative_change(old, new),
                "selection_role": "validation_selection" if split == "validation" else "post_hoc_test_diagnostic",
            }
        )
    for field in ("roc_auc", "average_precision", "brier_score"):
        old = float(baseline_training["validation_metrics"][field])
        new = float(branch_training["validation_metrics"][field])
        rows.append(
            {
                "metric": f"validation_probability_{field}",
                "baseline": old,
                "event_balanced": new,
                "absolute_change": new - old,
                "relative_change": _relative_change(old, new),
                "selection_role": "validation_selection",
            }
        )
    return rows


def _read_events(path):
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == "test" and row.get("patient_id") in TARGETS:
                rows.append(row)
    return rows


def _event_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["patient_id"]].append(row)
    result = {}
    for patient in TARGETS:
        patient_rows = grouped[patient]
        confirmation = np.asarray(
            [float(row["max_confirmation_probability"]) for row in patient_rows]
        )
        adjusted = np.asarray([float(row["max_adjusted_probability"]) for row in patient_rows])
        result[patient] = {
            "events": len(patient_rows),
            "detected": sum(str(row["onset_match"]).lower() == "true" for row in patient_rows),
            "diagnosis_counts": dict(sorted(Counter(row["diagnosis"] for row in patient_rows).items())),
            "confirmation_median": float(np.median(confirmation)),
            "confirmation_max": float(np.max(confirmation)),
            "adjusted_median": float(np.median(adjusted)),
            "adjusted_max": float(np.max(adjusted)),
        }
    return result


def _patient_rows(baseline, branch):
    rows = []
    for patient in TARGETS:
        old, new = baseline[patient], branch[patient]
        rows.append(
            {
                "patient_id": patient,
                "events": old["events"],
                "baseline_detected": old["detected"],
                "event_balanced_detected": new["detected"],
                "baseline_confirmation_median": old["confirmation_median"],
                "event_balanced_confirmation_median": new["confirmation_median"],
                "baseline_confirmation_max": old["confirmation_max"],
                "event_balanced_confirmation_max": new["confirmation_max"],
                "baseline_adjusted_max": old["adjusted_max"],
                "event_balanced_adjusted_max": new["adjusted_max"],
                "baseline_diagnosis_counts": json.dumps(old["diagnosis_counts"], sort_keys=True),
                "event_balanced_diagnosis_counts": json.dumps(new["diagnosis_counts"], sort_keys=True),
            }
        )
    return rows


def _report(summary, metrics, patients):
    lookup = {row["metric"]: row for row in metrics}
    lines = [
        "# 事件均衡确认模型对照报告",
        "",
        "## 结论",
        "",
        "该实验分支不通过验证集替换标准，应保留为失败但有信息价值的实验分支。",
        "事件均衡改善了窗口概率排序，但没有提高事件检出，并增加了误报与报警占空比。",
        "",
        "## 验证集",
        "",
    ]
    for name in (
        "validation_probability_roc_auc",
        "validation_probability_average_precision",
        "validation_event_sensitivity",
        "validation_false_alarms_per_hour",
        "validation_window_f1",
    ):
        row = lookup[name]
        lines.append(
            f"- `{name}`：{row['baseline']:.6f} -> {row['event_balanced']:.6f} "
            f"（变化 {row['absolute_change']:+.6f}）。"
        )
    lines.extend(["", "## 测试集后验诊断", ""])
    for name in (
        "test_event_sensitivity_diagnostic",
        "test_false_alarms_per_hour_diagnostic",
        "test_alarm_duty_cycle_diagnostic",
        "test_window_f1_diagnostic",
    ):
        row = lookup[name]
        lines.append(
            f"- `{name}`：{row['baseline']:.6f} -> {row['event_balanced']:.6f}。"
        )
    lines.extend(["", "## 目标患者", ""])
    for row in patients:
        lines.append(
            f"- `{row['patient_id']}`：检出 {row['baseline_detected']} -> "
            f"{row['event_balanced_detected']}；确认概率最大值 "
            f"{row['baseline_confirmation_max']:.4f} -> {row['event_balanced_confirmation_max']:.4f}。"
        )
    lines.extend(
        [
            "",
            "## 判定依据",
            "",
            f"- 验证事件灵敏度不下降：{summary['acceptance_checks']['validation_event_sensitivity_not_lower']}。",
            f"- 验证误报率不增加：{summary['acceptance_checks']['validation_false_alarm_rate_not_higher']}。",
            f"- 分支接受：{summary['accepted']}。",
            "- 测试集结果只作后验诊断，不参与接受判定或后续调参。",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-metrics", required=True)
    parser.add_argument("--branch-metrics", required=True)
    parser.add_argument("--baseline-training", required=True)
    parser.add_argument("--branch-training", required=True)
    parser.add_argument("--baseline-events", required=True)
    parser.add_argument("--branch-events", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    baseline_metrics = _json(args.baseline_metrics)
    branch_metrics = _json(args.branch_metrics)
    baseline_training = _json(args.baseline_training)
    branch_training = _json(args.branch_training)
    metrics = _metric_rows(
        baseline_metrics, branch_metrics, baseline_training, branch_training
    )
    baseline_events = _event_summary(_read_events(args.baseline_events))
    branch_events = _event_summary(_read_events(args.branch_events))
    patients = _patient_rows(baseline_events, branch_events)

    sensitivity_ok = (
        branch_metrics["validation"]["event"]["event_sensitivity"]
        >= baseline_metrics["validation"]["event"]["event_sensitivity"]
    )
    false_alarm_ok = (
        branch_metrics["validation"]["event"]["false_alarms_per_hour"]
        <= baseline_metrics["validation"]["event"]["false_alarms_per_hour"]
    )
    summary = {
        "experiment": "event_balanced_460d_confirmation",
        "decision_source": "validation only",
        "accepted": bool(sensitivity_ok and false_alarm_ok),
        "acceptance_checks": {
            "validation_event_sensitivity_not_lower": bool(sensitivity_ok),
            "validation_false_alarm_rate_not_higher": bool(false_alarm_ok),
        },
        "test_policy": "post-hoc diagnostic only; not used for acceptance or tuning",
        "training_event_count": branch_training["training_event_count"],
        "training_event_length_quantiles_windows": branch_training[
            "training_event_length_quantiles_windows"
        ],
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "metric_comparison.csv", metrics)
    _write_csv(output / "target_patient_comparison.csv", patients)
    (output / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output / "comparison_report.md").write_text(
        _report(summary, metrics, patients), encoding="utf-8-sig"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
