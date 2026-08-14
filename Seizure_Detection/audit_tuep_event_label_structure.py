"""Audit TUEP event-label structure without loading feature matrices.

The audit is intentionally limited to the frozen training and validation
partitions by default.  It identifies very short events and records whose
single positive interval covers nearly the entire available recording.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


SPLIT_NAMES = ("train", "validation", "test")


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--include-splits",
        nargs="+",
        choices=SPLIT_NAMES,
        default=["train", "validation"],
    )
    parser.add_argument("--short-event-seconds", type=float, default=10.0)
    parser.add_argument("--near-full-coverage", type=float, default=0.99)
    return parser.parse_args()


def _fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _write_csv(path, rows, fieldnames):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _record_boundaries(patient_ids, record_ids):
    if patient_ids.size == 0:
        return np.asarray([0], dtype=np.int64)
    changed = (patient_ids[1:] != patient_ids[:-1]) | (
        record_ids[1:] != record_ids[:-1]
    )
    return np.concatenate(
        [
            np.asarray([0], dtype=np.int64),
            np.flatnonzero(changed).astype(np.int64) + 1,
            np.asarray([patient_ids.size], dtype=np.int64),
        ]
    )


def _positive_groups(labels, starts_seconds, window_seconds):
    positive = np.flatnonzero(labels == 1)
    if positive.size == 0:
        return []
    gaps = (
        (positive[1:] != positive[:-1] + 1)
        | (
            starts_seconds[positive[1:]] - starts_seconds[positive[:-1]]
            > window_seconds + 1e-6
        )
    )
    boundaries = np.concatenate(
        [
            np.asarray([0], dtype=np.int64),
            np.flatnonzero(gaps).astype(np.int64) + 1,
            np.asarray([positive.size], dtype=np.int64),
        ]
    )
    return [positive[left:right] for left, right in zip(boundaries[:-1], boundaries[1:])]


def audit_label_structure(
    labels,
    patient_ids,
    record_ids,
    starts_seconds,
    split_codes,
    window_seconds,
    include_splits,
    short_event_seconds,
    near_full_coverage,
):
    """Return event and record rows for the requested frozen partitions."""
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    size = labels.size
    for name, values in (
        ("patient_ids", patient_ids),
        ("record_ids", record_ids),
        ("starts_seconds", starts_seconds),
        ("split_codes", split_codes),
    ):
        if values.ndim != 1 or values.size != size:
            raise ValueError(f"{name} must have {size} rows")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if short_event_seconds <= 0:
        raise ValueError("short_event_seconds must be positive")
    if not 0 < near_full_coverage <= 1:
        raise ValueError("near_full_coverage must be in (0, 1]")

    included_codes = {SPLIT_NAMES.index(name) for name in include_splits}
    seen_records = set()
    event_rows = []
    record_rows = []
    event_counters = {name: 0 for name in SPLIT_NAMES}

    boundaries = _record_boundaries(patient_ids, record_ids)
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        left = int(left)
        right = int(right)
        patient_id = str(patient_ids[left])
        record_id = str(record_ids[left])
        record_key = (patient_id, record_id)
        if record_key in seen_records:
            raise ValueError(f"record rows are not contiguous: {record_key}")
        seen_records.add(record_key)

        record_split_codes = np.unique(split_codes[left:right])
        if record_split_codes.size != 1:
            raise ValueError(f"record crosses frozen splits: {record_key}")
        split_code = int(record_split_codes[0])
        if split_code not in included_codes:
            continue
        split = SPLIT_NAMES[split_code]

        record_labels = labels[left:right]
        record_starts = starts_seconds[left:right]
        if np.any(np.diff(record_starts) < -1e-6):
            raise ValueError(f"window starts are not monotonic: {record_key}")
        groups = _positive_groups(record_labels, record_starts, window_seconds)
        window_count = int(right - left)
        positive_window_count = int(np.sum(record_labels == 1))
        record_start = float(record_starts[0])
        record_end = float(record_starts[-1] + window_seconds)
        record_span = float(record_end - record_start)
        positive_coverage = positive_window_count / max(window_count, 1)
        single_near_full = False

        for group in groups:
            event_start = float(record_starts[group[0]])
            event_end = float(record_starts[group[-1]] + window_seconds)
            duration = float(event_end - event_start)
            event_counters[split] += 1
            starts_near_record_start = event_start - record_start <= window_seconds + 1e-6
            ends_near_record_end = record_end - event_end <= window_seconds + 1e-6
            near_full = bool(
                len(groups) == 1
                and positive_coverage >= near_full_coverage
                and starts_near_record_start
                and ends_near_record_end
            )
            single_near_full = single_near_full or near_full
            if near_full:
                event_class = "near_full_record"
            elif duration <= short_event_seconds + 1e-6:
                event_class = "short"
            else:
                event_class = "regular"
            event_rows.append(
                {
                    "split": split,
                    "event_id": f"{split}-event-{event_counters[split]:04d}",
                    "patient_id": patient_id,
                    "record_id": record_id,
                    "event_start_seconds": event_start,
                    "event_end_seconds": event_end,
                    "event_duration_seconds": duration,
                    "event_window_count": int(group.size),
                    "record_window_count": window_count,
                    "record_positive_window_count": positive_window_count,
                    "record_positive_coverage": positive_coverage,
                    "record_span_seconds": record_span,
                    "event_class": event_class,
                    "near_full_record": near_full,
                }
            )

        record_rows.append(
            {
                "split": split,
                "patient_id": patient_id,
                "record_id": record_id,
                "record_start_seconds": record_start,
                "record_end_seconds": record_end,
                "record_span_seconds": record_span,
                "window_count": window_count,
                "positive_window_count": positive_window_count,
                "positive_coverage": positive_coverage,
                "event_count": len(groups),
                "has_near_full_event": single_near_full,
            }
        )
    return event_rows, record_rows


def _summarize(event_rows, record_rows, include_splits):
    summaries = []
    for split in include_splits:
        events = [row for row in event_rows if row["split"] == split]
        records = [row for row in record_rows if row["split"] == split]
        patients = {row["patient_id"] for row in records}
        class_counts = {
            event_class: sum(row["event_class"] == event_class for row in events)
            for event_class in ("short", "regular", "near_full_record")
        }
        class_windows = {
            event_class: sum(
                row["event_window_count"]
                for row in events
                if row["event_class"] == event_class
            )
            for event_class in ("short", "regular", "near_full_record")
        }
        durations = np.asarray(
            [row["event_duration_seconds"] for row in events], dtype=float
        )
        summaries.append(
            {
                "split": split,
                "patients": len(patients),
                "records": len(records),
                "windows": sum(row["window_count"] for row in records),
                "positive_windows": sum(row["positive_window_count"] for row in records),
                "events": len(events),
                "short_events": class_counts["short"],
                "regular_events": class_counts["regular"],
                "near_full_record_events": class_counts["near_full_record"],
                "short_positive_windows": class_windows["short"],
                "regular_positive_windows": class_windows["regular"],
                "near_full_positive_windows": class_windows["near_full_record"],
                "event_duration_p0_seconds": float(np.min(durations)) if durations.size else None,
                "event_duration_p25_seconds": float(np.quantile(durations, 0.25)) if durations.size else None,
                "event_duration_p50_seconds": float(np.quantile(durations, 0.5)) if durations.size else None,
                "event_duration_p75_seconds": float(np.quantile(durations, 0.75)) if durations.size else None,
                "event_duration_p100_seconds": float(np.max(durations)) if durations.size else None,
            }
        )
    return summaries


def _render_report(summary):
    audited = ", ".join(summary["audited_splits"])
    if "test" in summary["audited_splits"]:
        test_boundary = (
            "- 测试集只作后验标签结构诊断，不参与模型、权重、阈值或报警参数选择。"
        )
    else:
        test_boundary = "- 测试集未纳入本次分层分析。"
    lines = [
        f"# TUEP 事件标注结构审计（{audited}）",
        "",
        "## 审计边界",
        "",
        f"- 审计划分：{audited}。",
        test_boundary,
        f"- 短事件：持续时间不超过 {summary['thresholds']['short_event_seconds']:g} 秒。",
        f"- 近整段标注：单一事件覆盖至少 {summary['thresholds']['near_full_coverage']:.1%} 的记录窗口，且事件边界距记录两端均不超过一个窗口。",
        "",
        "## 分层结果",
        "",
        "| 划分 | 患者 | 记录 | 窗口 | 正窗口 | 事件 | 短事件 | 常规事件 | 近整段事件 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["split_summaries"]:
        lines.append(
            f"| {row['split']} | {row['patients']} | {row['records']} | "
            f"{row['windows']} | {row['positive_windows']} | {row['events']} | "
            f"{row['short_events']} | {row['regular_events']} | "
            f"{row['near_full_record_events']} |"
        )
    lines.extend(
        [
            "",
            "## 工程判定",
            "",
            "- 近整段事件应作为独立标注层处理，不能与普通发作仅通过反事件长度权重混合。",
            "- 短事件需要在训练开发集内部单独报告事件召回率，并检查 3/5 因果投票对其可检出性的影响。",
            "- 本审计只描述标签结构，不证明近整段标注错误；是否属于真实持续发作仍需回看原始 CSV_BI/EDF 或由专家复核。",
            "- 后续模型与阈值选择只能使用训练集内层验证和冻结验证集，不应使用当前测试诊断结果调参。",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    args = _parse_args()
    data_path = Path(args.data).resolve()
    split_path = Path(args.split_indices).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    with np.load(data_path, allow_pickle=False) as data:
        labels = np.asarray(data["labels"], dtype=np.int8)
        patient_ids = np.asarray(data["patient_ids"]).astype(str)
        record_ids = np.asarray(data["record_ids"]).astype(str)
        starts_seconds = np.asarray(data["starts_seconds"], dtype=np.float64)
        window_seconds = float(data["window_seconds"])
        feature_schema_id = str(data["feature_schema_id"])

    with np.load(split_path, allow_pickle=False) as split:
        split_codes = np.full(labels.size, 255, dtype=np.uint8)
        for code, name in enumerate(SPLIT_NAMES):
            indices = np.asarray(split[name], dtype=np.int64)
            if np.any(split_codes[indices] != 255):
                raise ValueError("split indices overlap")
            split_codes[indices] = code
    if np.any(split_codes == 255):
        raise ValueError("split indices do not cover all rows")

    event_rows, record_rows = audit_label_structure(
        labels=labels,
        patient_ids=patient_ids,
        record_ids=record_ids,
        starts_seconds=starts_seconds,
        split_codes=split_codes,
        window_seconds=window_seconds,
        include_splits=args.include_splits,
        short_event_seconds=args.short_event_seconds,
        near_full_coverage=args.near_full_coverage,
    )
    split_summaries = _summarize(event_rows, record_rows, args.include_splits)
    summary = {
        "format_version": 1,
        "audit_type": "tuep_event_label_structure",
        "audited_splits": args.include_splits,
        "feature_schema_id": feature_schema_id,
        "window_seconds": window_seconds,
        "thresholds": {
            "short_event_seconds": args.short_event_seconds,
            "near_full_coverage": args.near_full_coverage,
            "near_record_boundary_tolerance_seconds": window_seconds,
        },
        "split_summaries": split_summaries,
        "near_full_events": [
            row for row in event_rows if row["event_class"] == "near_full_record"
        ],
        "data_fingerprint": _fingerprint(data_path),
        "split_fingerprint": _fingerprint(split_path),
        "test_policy": (
            "post-hoc label-structure diagnostic only; no test-derived tuning"
            if "test" in args.include_splits
            else "test excluded; no test-derived tuning"
        ),
        "interpretation_limit": "near-full coverage is a structural flag, not proof of annotation error",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
    }

    _write_csv(output / "event_label_audit.csv", event_rows, list(event_rows[0]))
    _write_csv(output / "record_label_audit.csv", record_rows, list(record_rows[0]))
    _write_csv(
        output / "split_label_summary.csv",
        split_summaries,
        list(split_summaries[0]),
    )
    (output / "event_label_audit_summary.json").write_text(
        json.dumps(_json_ready(summary), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    (output / "event_label_audit_report.md").write_text(
        _render_report(summary), encoding="utf-8"
    )
    print(json.dumps(_json_ready(summary), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
