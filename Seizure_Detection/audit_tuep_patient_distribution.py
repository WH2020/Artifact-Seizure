"""Audit patient-level TUEP annotation, signal, and feature distributions.

The audit is diagnostic only. It never changes a model, split, threshold, or
source recording. Enhanced 460-D features are deterministically rebuilt from
the frozen 80-D WindowBatch one record at a time, which avoids loading the
3.7 GB enhanced NPZ into memory.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import zipfile

import numpy as np

try:
    from .optimized_pipeline.enhanced_features import augment_ceribell_features
    from .prepare_tuar_optimized import (
        CERIBELL8_CHANNELS,
        CERIBELL8_ELECTRODE_PAIRS,
        TARGET_RATE_HZ,
        _normalize_label,
        _scale_to_uv,
    )
    from .prepare_tuep_optimized import read_binary_annotations
except ImportError:
    from optimized_pipeline.enhanced_features import augment_ceribell_features
    from prepare_tuar_optimized import (
        CERIBELL8_CHANNELS,
        CERIBELL8_ELECTRODE_PAIRS,
        TARGET_RATE_HZ,
        _normalize_label,
        _scale_to_uv,
    )
    from prepare_tuep_optimized import read_binary_annotations


TARGET_PATIENTS = (
    "tuep::aaaaaoom",
    "tuep::aaaaaooo",
    "tuep::aaaaapkm",
)
FEATURES_PER_CHANNEL = (
    "log_rms",
    "log_robust_range_p95_p5",
    "normalized_line_length",
    "spectral_entropy",
    "high_frequency_ratio_ge_80hz",
    "haar_approximation_relative_energy",
    "haar_d4_relative_energy",
    "haar_d3_relative_energy",
    "haar_d2_relative_energy",
    "haar_d1_relative_energy",
)
DEFAULT_BASE_NPZ = Path("results/optimized/tuep_v3_1_0_ceribell8_windows.npz")
DEFAULT_AUDIT = Path("results/optimized/tuep_v3_1_0_ceribell8_audit.json")
DEFAULT_SPLIT_AUDIT = Path("results/optimized/tuep_v3_1_0_seed42_split_audit.json")
DEFAULT_EVENT_DIAGNOSIS = Path(
    "results/optimized/replaced_cascade_enhanced460_tuep_v3_1_0_seed42/"
    "event_diagnosis/event_diagnosis.csv"
)
DEFAULT_OUTPUT = Path(
    "results/optimized/replaced_cascade_enhanced460_tuep_v3_1_0_seed42/"
    "patient_distribution_audit"
)
DEFAULT_CANDIDATE_MODEL = DEFAULT_OUTPUT.parent / "candidate_model.ubj"
DEFAULT_CONFIRMATION_MODEL = DEFAULT_OUTPUT.parent / "confirmation_model.ubj"


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-npz", type=Path, default=DEFAULT_BASE_NPZ)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--split-audit", type=Path, default=DEFAULT_SPLIT_AUDIT)
    parser.add_argument("--event-diagnosis", type=Path, default=DEFAULT_EVENT_DIAGNOSIS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--candidate-model", type=Path, default=DEFAULT_CANDIDATE_MODEL)
    parser.add_argument("--confirmation-model", type=Path, default=DEFAULT_CONFIRMATION_MODEL)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--targets", nargs="+", default=list(TARGET_PATIENTS))
    parser.add_argument("--references-per-target", type=int, default=2)
    parser.add_argument("--percentile-sample-limit", type=int, default=20000)
    parser.add_argument("--skip-raw", action="store_true")
    parser.add_argument(
        "--raw-scope",
        choices=("target", "selected"),
        default="target",
        help="Audit seizure-containing raw records for targets only or targets plus references.",
    )
    return parser.parse_args()


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_cell(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _safe_float(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _percentile(values, q):
    values = np.asarray(values, dtype=float)
    return _safe_float(np.percentile(values, q)) if values.size else None


def _write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _feature_names_80():
    return [
        f"{channel}::{feature}"
        for channel in CERIBELL8_CHANNELS
        for feature in FEATURES_PER_CHANNEL
    ]


def _feature_names_460():
    base = _feature_names_80()
    temporal = []
    for seconds in (2, 5):
        temporal.extend(f"mean_{seconds}s::{name}" for name in base)
        temporal.extend(f"std_{seconds}s::{name}" for name in base)
    spatial = [
        f"spatial_{stat}::{feature}"
        for stat in (
            "mean",
            "std",
            "maximum",
            "minimum",
            "left_right_delta",
            "left_right_abs_delta",
        )
        for feature in FEATURES_PER_CHANNEL
    ]
    names = base + temporal + spatial
    if len(names) != 460:
        raise AssertionError(f"invalid enhanced feature name count: {len(names)}")
    return names


def _profile_records(records):
    durations = np.asarray([float(item["duration_seconds"]) for item in records], dtype=float)
    montages = Counter(item["source_montage"] for item in records)
    rates = Counter(str(float(item["source_sampling_rate_hz"])) for item in records)
    windows = sum(int(item["windows"]) for item in records)
    positive_windows = sum(int(item["positive_windows"]) for item in records)
    windowized_events = sum(int(item["windowized_seizure_events"]) for item in records)
    return {
        "records": len(records),
        "sessions": len({item["session"] for item in records}),
        "total_seconds": float(durations.sum()),
        "total_hours": float(durations.sum() / 3600.0),
        "windows": windows,
        "positive_windows": positive_windows,
        "negative_windows": windows - positive_windows,
        "raw_seizure_events": sum(int(item["raw_seizure_events"]) for item in records),
        "merged_seizure_events": sum(int(item["merged_seizure_events"]) for item in records),
        "windowized_seizure_events": windowized_events,
        "positive_windows_per_event": (
            positive_windows / windowized_events if windowized_events else None
        ),
        "montage_counts": dict(sorted(montages.items())),
        "sampling_rate_counts": dict(sorted(rates.items(), key=lambda item: float(item[0]))),
        "record_duration_p1_seconds": _percentile(durations, 1),
        "record_duration_p50_seconds": _percentile(durations, 50),
        "record_duration_p99_seconds": _percentile(durations, 99),
    }


def _patient_profiles(audit):
    grouped = defaultdict(list)
    for record in audit["records"]:
        grouped[record["patient_id"]].append(record)
    return {patient: _profile_records(records) for patient, records in grouped.items()}, grouped


def _profile_vector(profile):
    montages = profile["montage_counts"]
    rates = profile["sampling_rate_counts"]
    total_records = max(profile["records"], 1)
    return np.asarray(
        [
            math.log1p(profile["records"]),
            math.log1p(profile["total_hours"]),
            math.log1p(profile["windowized_seizure_events"]),
            math.log1p(profile["positive_windows"]),
            montages.get("01_tcp_ar", 0) / total_records,
            montages.get("02_tcp_le", 0) / total_records,
            montages.get("03_tcp_ar_a", 0) / total_records,
            rates.get("256.0", 0) / total_records,
            rates.get("250.0", 0) / total_records,
        ],
        dtype=float,
    )


def _select_references(targets, train_positive, profiles, per_target):
    missing = [patient for patient in targets if patient not in profiles]
    if missing:
        raise ValueError(f"target patients missing from audit: {missing}")
    candidates = [patient for patient in train_positive if patient in profiles]
    if not candidates:
        raise ValueError("split audit has no train seizure-positive patients")
    all_patients = list(targets) + candidates
    matrix = np.vstack([_profile_vector(profiles[patient]) for patient in all_patients])
    scale = matrix.std(axis=0)
    scale[scale < 1e-8] = 1.0
    rows = []
    selected = set()
    for target in targets:
        target_vector = _profile_vector(profiles[target])
        ranking = sorted(
            (
                float(np.linalg.norm((_profile_vector(profiles[candidate]) - target_vector) / scale)),
                candidate,
            )
            for candidate in candidates
        )
        for rank, (distance, patient) in enumerate(ranking[:per_target], start=1):
            selected.add(patient)
            rows.append(
                {
                    "target_patient_id": target,
                    "rank": rank,
                    "reference_patient_id": patient,
                    "standardized_profile_distance": distance,
                    "matching_fields": (
                        "records,total_hours,windowized_events,positive_windows,"
                        "montage_fractions,sampling_rate_fractions"
                    ),
                }
            )
    return sorted(selected), rows


def _read_npy_member(npz_path, member):
    with zipfile.ZipFile(npz_path) as archive, archive.open(member) as handle:
        return np.lib.format.read_array(handle, allow_pickle=False)


def _open_npy_stream(npz_path, member):
    archive = zipfile.ZipFile(npz_path)
    handle = archive.open(member)
    version = np.lib.format.read_magic(handle)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
    elif version == (2, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
    else:
        shape, fortran_order, dtype = np.lib.format._read_array_header(handle, version)
    if fortran_order:
        handle.close()
        archive.close()
        raise ValueError(f"streaming Fortran-order arrays is unsupported: {npz_path}:{member}")
    return archive, handle, tuple(shape), np.dtype(dtype)


def _read_exact(handle, size):
    chunks = []
    remaining = int(size)
    while remaining:
        chunk = handle.read(remaining)
        if not chunk:
            raise EOFError(f"unexpected end of compressed NPY member; missing {remaining} bytes")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class FeatureStats:
    def __init__(self, dimension, expected_count, sample_limit):
        self.dimension = int(dimension)
        self.count = 0
        self.finite_count = np.zeros(dimension, dtype=np.int64)
        self.nan_count = np.zeros(dimension, dtype=np.int64)
        self.inf_count = np.zeros(dimension, dtype=np.int64)
        self.total = np.zeros(dimension, dtype=np.float64)
        self.total_square = np.zeros(dimension, dtype=np.float64)
        self.minimum = np.full(dimension, np.inf, dtype=np.float64)
        self.maximum = np.full(dimension, -np.inf, dtype=np.float64)
        self.sample_stride = max(1, math.ceil(max(int(expected_count), 1) / sample_limit))
        self.sample_limit = int(sample_limit)
        self.samples = []

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.dimension:
            raise ValueError(f"invalid feature block shape {values.shape}, expected (*,{self.dimension})")
        if not values.size:
            return
        finite = np.isfinite(values)
        self.finite_count += finite.sum(axis=0)
        self.nan_count += np.isnan(values).sum(axis=0)
        self.inf_count += np.isinf(values).sum(axis=0)
        cleaned = np.where(finite, values, 0.0)
        self.total += cleaned.sum(axis=0)
        self.total_square += np.square(cleaned).sum(axis=0)
        self.minimum = np.minimum(
            self.minimum, np.min(np.where(finite, values, np.inf), axis=0)
        )
        self.maximum = np.maximum(
            self.maximum, np.max(np.where(finite, values, -np.inf), axis=0)
        )
        positions = np.arange(self.count, self.count + values.shape[0])
        sampled = values[positions % self.sample_stride == 0]
        remaining = self.sample_limit - sum(item.shape[0] for item in self.samples)
        if remaining > 0 and sampled.size:
            self.samples.append(sampled[:remaining].astype(np.float32, copy=True))
        self.count += values.shape[0]

    def finalize(self):
        denominator = np.maximum(self.finite_count, 1)
        mean = self.total / denominator
        variance = np.maximum(self.total_square / denominator - np.square(mean), 0.0)
        sample = np.concatenate(self.samples, axis=0) if self.samples else np.empty((0, self.dimension))
        percentiles = (
            np.nanpercentile(np.where(np.isfinite(sample), sample, np.nan), [1, 50, 99], axis=0)
            if sample.size
            else np.full((3, self.dimension), np.nan)
        )
        return {
            "count": self.count,
            "finite_count": self.finite_count,
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "mean": mean,
            "std": np.sqrt(variance),
            "min": self.minimum,
            "max": self.maximum,
            "p1": percentiles[0],
            "p50": percentiles[1],
            "p99": percentiles[2],
            "percentile_sample_count": sample.shape[0],
            "percentile_sample_stride": self.sample_stride,
        }


def _group_specs(targets, references, train_positive, profiles):
    specs = {}
    for role, patients in (("target", targets), ("reference", references)):
        for patient in patients:
            profile = profiles[patient]
            for subset, count in (
                ("all", profile["windows"]),
                ("positive", profile["positive_windows"]),
                ("negative", profile["negative_windows"]),
            ):
                specs[f"{patient}::{subset}"] = {
                    "patient_id": patient,
                    "subset": subset,
                    "role": role,
                    "expected_count": count,
                }
    baseline_count = sum(profiles[patient]["positive_windows"] for patient in train_positive)
    specs["train_positive_baseline"] = {
        "patient_id": "",
        "subset": "positive",
        "role": "train_positive_baseline",
        "expected_count": baseline_count,
    }
    return specs


def _update_patient_groups(accumulators, patient, base, enhanced, labels, targets, references, train_positive):
    if patient in targets or patient in references:
        for dimension, values in ((80, base), (460, enhanced)):
            accumulators[dimension][f"{patient}::all"].update(values)
            accumulators[dimension][f"{patient}::positive"].update(values[labels == 1])
            accumulators[dimension][f"{patient}::negative"].update(values[labels == 0])
    if patient in train_positive:
        for dimension, values in ((80, base), (460, enhanced)):
            accumulators[dimension]["train_positive_baseline"].update(values[labels == 1])


def _audit_features(base_npz, records, profiles, targets, references, train_positive, sample_limit):
    labels = _read_npy_member(base_npz, "labels.npy").astype(np.int8, copy=False)
    expected_windows = sum(int(record["windows"]) for record in records)
    if labels.shape != (expected_windows,):
        raise ValueError(f"label shape {labels.shape} does not match audit windows {expected_windows}")
    specs = _group_specs(targets, references, train_positive, profiles)
    accumulators = {
        dimension: {
            group: FeatureStats(dimension, spec["expected_count"], sample_limit)
            for group, spec in specs.items()
        }
        for dimension in (80, 460)
    }
    selected = set(targets) | set(references) | set(train_positive)
    archive, handle, shape, dtype = _open_npy_stream(base_npz, "features.npy")
    if shape != (expected_windows, 80):
        handle.close()
        archive.close()
        raise ValueError(f"base feature shape {shape} does not match expected {(expected_windows, 80)}")
    offset = 0
    try:
        for record_index, record in enumerate(records, start=1):
            count = int(record["windows"])
            byte_count = count * 80 * dtype.itemsize
            block = np.frombuffer(_read_exact(handle, byte_count), dtype=dtype).reshape(count, 80)
            patient = record["patient_id"]
            if patient in selected:
                record_labels = labels[offset : offset + count]
                ids = np.full(count, patient)
                record_ids = np.full(count, record["record_id"])
                starts = np.arange(count, dtype=float)
                enhanced = augment_ceribell_features(block, ids, record_ids, starts, (2, 5))
                _update_patient_groups(
                    accumulators,
                    patient,
                    block,
                    enhanced,
                    record_labels,
                    set(targets),
                    set(references),
                    set(train_positive),
                )
            offset += count
            if record_index % 250 == 0:
                print(f"feature audit: {record_index}/{len(records)} records")
        if offset != expected_windows:
            raise AssertionError(f"consumed {offset} windows, expected {expected_windows}")
        trailing = handle.read(1)
        if trailing:
            raise ValueError("features.npy has trailing data beyond its declared shape")
    finally:
        handle.close()
        archive.close()
    finalized = {
        dimension: {group: stats.finalize() for group, stats in groups.items()}
        for dimension, groups in accumulators.items()
    }
    for dimension, groups in finalized.items():
        for group, summary in groups.items():
            expected = specs[group]["expected_count"]
            if summary["count"] != expected:
                raise ValueError(
                    f"{dimension}-D group {group} has {summary['count']} rows, expected {expected}"
                )
    return finalized, specs


def _feature_rows(finalized, specs, dimension):
    names = _feature_names_80() if dimension == 80 else _feature_names_460()
    rows = []
    for group, summary in finalized[dimension].items():
        spec = specs[group]
        for index, name in enumerate(names):
            rows.append(
                {
                    "group_id": group,
                    "patient_id": spec["patient_id"],
                    "role": spec["role"],
                    "subset": spec["subset"],
                    "feature_index": index,
                    "feature_name": name,
                    "count": summary["count"],
                    "finite_count": int(summary["finite_count"][index]),
                    "nan_count": int(summary["nan_count"][index]),
                    "inf_count": int(summary["inf_count"][index]),
                    "mean": _safe_float(summary["mean"][index]),
                    "std": _safe_float(summary["std"][index]),
                    "p1": _safe_float(summary["p1"][index]),
                    "p50": _safe_float(summary["p50"][index]),
                    "p99": _safe_float(summary["p99"][index]),
                    "min": _safe_float(summary["min"][index]),
                    "max": _safe_float(summary["max"][index]),
                    "percentile_sample_count": summary["percentile_sample_count"],
                    "percentile_sample_stride": summary["percentile_sample_stride"],
                }
            )
    return rows


def _shift_rows(finalized, targets, dimension):
    names = _feature_names_80() if dimension == 80 else _feature_names_460()
    baseline = finalized[dimension]["train_positive_baseline"]
    rows = []
    summaries = []
    for patient in targets:
        target = finalized[dimension][f"{patient}::positive"]
        denominator = baseline["std"]
        valid = np.isfinite(denominator) & (denominator > 1e-8)
        z = np.full(dimension, np.nan)
        z[valid] = (target["mean"][valid] - baseline["mean"][valid]) / denominator[valid]
        for index, name in enumerate(names):
            rows.append(
                {
                    "patient_id": patient,
                    "feature_index": index,
                    "feature_name": name,
                    "patient_positive_mean": _safe_float(target["mean"][index]),
                    "train_positive_mean": _safe_float(baseline["mean"][index]),
                    "train_positive_std": _safe_float(baseline["std"][index]),
                    "standardized_mean_shift": _safe_float(z[index]),
                    "absolute_standardized_mean_shift": _safe_float(abs(z[index])),
                }
            )
        finite_abs = np.abs(z[np.isfinite(z)])
        summaries.append(
            {
                "patient_id": patient,
                "feature_dimension": dimension,
                "positive_windows": target["count"],
                "median_absolute_z_shift": _percentile(finite_abs, 50),
                "p95_absolute_z_shift": _percentile(finite_abs, 95),
                "maximum_absolute_z_shift": _safe_float(finite_abs.max()) if finite_abs.size else None,
                "features_abs_z_ge_2": int((finite_abs >= 2).sum()),
                "features_abs_z_ge_3": int((finite_abs >= 3).sum()),
            }
        )
    return rows, summaries


def _channel_shift_rows(shift_rows_80):
    grouped = defaultdict(list)
    for row in shift_rows_80:
        channel_index = int(row["feature_index"]) // len(FEATURES_PER_CHANNEL)
        value = row["absolute_standardized_mean_shift"]
        if value is not None:
            grouped[(row["patient_id"], channel_index)].append(float(value))
    rows = []
    for (patient, channel_index), values in sorted(grouped.items()):
        values = np.asarray(values)
        rows.append(
            {
                "patient_id": patient,
                "channel_index": channel_index,
                "channel_name": CERIBELL8_CHANNELS[channel_index],
                "median_absolute_z_shift": _percentile(values, 50),
                "maximum_absolute_z_shift": _safe_float(values.max()),
                "features_abs_z_ge_2": int((values >= 2).sum()),
            }
        )
    return rows


def _within_patient_separation(finalized, targets, dimension):
    names = _feature_names_80() if dimension == 80 else _feature_names_460()
    rows = []
    summaries = []
    for patient in targets:
        positive = finalized[dimension][f"{patient}::positive"]
        negative = finalized[dimension][f"{patient}::negative"]
        pooled_std = np.sqrt(
            (np.square(positive["std"]) + np.square(negative["std"])) / 2.0
        )
        valid = np.isfinite(pooled_std) & (pooled_std > 1e-8)
        effect = np.full(dimension, np.nan)
        effect[valid] = (
            positive["mean"][valid] - negative["mean"][valid]
        ) / pooled_std[valid]
        for index, name in enumerate(names):
            rows.append(
                {
                    "patient_id": patient,
                    "feature_index": index,
                    "feature_name": name,
                    "positive_mean": _safe_float(positive["mean"][index]),
                    "negative_mean": _safe_float(negative["mean"][index]),
                    "pooled_std": _safe_float(pooled_std[index]),
                    "standardized_positive_negative_difference": _safe_float(effect[index]),
                    "absolute_standardized_difference": _safe_float(abs(effect[index])),
                }
            )
        finite_abs = np.abs(effect[np.isfinite(effect)])
        summaries.append(
            {
                "patient_id": patient,
                "feature_dimension": dimension,
                "positive_windows": positive["count"],
                "negative_windows": negative["count"],
                "median_absolute_positive_negative_difference": _percentile(finite_abs, 50),
                "p95_absolute_positive_negative_difference": _percentile(finite_abs, 95),
                "maximum_absolute_positive_negative_difference": (
                    _safe_float(finite_abs.max()) if finite_abs.size else None
                ),
                "features_absolute_difference_ge_1": int((finite_abs >= 1).sum()),
                "features_absolute_difference_ge_2": int((finite_abs >= 2).sum()),
            }
        )
    return rows, summaries


def _model_feature_importance(model_path, feature_names):
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError("xgboost is unavailable; model importance audit cannot run") from error
    model = XGBClassifier()
    model.load_model(model_path)
    booster = model.get_booster()
    importance_maps = {
        importance_type: booster.get_score(importance_type=importance_type)
        for importance_type in ("gain", "weight", "cover", "total_gain", "total_cover")
    }
    rows = []
    for index, name in enumerate(feature_names):
        key = f"f{index}"
        rows.append(
            {
                "feature_index": index,
                "feature_name": name,
                **{
                    importance_type: float(values.get(key, 0.0))
                    for importance_type, values in importance_maps.items()
                },
            }
        )
    return rows


def _importance_weighted_patient_summary(
    targets,
    model_name,
    dimension,
    importance_rows,
    shift_rows,
    separation_rows,
):
    gain = np.asarray([float(row["gain"]) for row in importance_rows], dtype=float)
    gain_total = float(gain.sum())
    normalized_gain = gain / gain_total if gain_total > 0 else np.zeros_like(gain)
    shift_lookup = {
        (row["patient_id"], int(row["feature_index"])): row["standardized_mean_shift"]
        for row in shift_rows
    }
    separation_lookup = {
        (row["patient_id"], int(row["feature_index"])): row[
            "standardized_positive_negative_difference"
        ]
        for row in separation_rows
    }
    top_indices = np.argsort(gain)[::-1][:20]
    summaries = []
    for patient in targets:
        shift = np.asarray(
            [shift_lookup.get((patient, index), np.nan) for index in range(dimension)],
            dtype=float,
        )
        separation = np.asarray(
            [
                separation_lookup.get((patient, index), np.nan)
                for index in range(dimension)
            ],
            dtype=float,
        )
        valid_shift = np.isfinite(shift)
        valid_separation = np.isfinite(separation)
        shift_weight = normalized_gain * valid_shift
        separation_weight = normalized_gain * valid_separation
        summaries.append(
            {
                "patient_id": patient,
                "model": model_name,
                "feature_dimension": dimension,
                "importance_gain_total": gain_total,
                "importance_weighted_absolute_train_shift": (
                    float(np.sum(np.abs(shift[valid_shift]) * shift_weight[valid_shift]) / shift_weight.sum())
                    if shift_weight.sum() > 0
                    else None
                ),
                "importance_weighted_absolute_positive_negative_difference": (
                    float(
                        np.sum(
                            np.abs(separation[valid_separation])
                            * separation_weight[valid_separation]
                        )
                        / separation_weight.sum()
                    )
                    if separation_weight.sum() > 0
                    else None
                ),
                "top20_gain_feature_median_absolute_positive_negative_difference": (
                    _percentile(np.abs(separation[top_indices][np.isfinite(separation[top_indices])]), 50)
                ),
                "top20_gain_features_with_absolute_difference_ge_1": int(
                    (np.abs(separation[top_indices][np.isfinite(separation[top_indices])]) >= 1).sum()
                ),
            }
        )
    return summaries


def _event_diagnosis_rows(path, targets):
    if not Path(path).is_file():
        return []
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == "test" and row.get("patient_id") in targets:
                rows.append(row)
    return rows


def _raw_record_audit(path):
    try:
        import pyedflib
    except ImportError as error:
        raise RuntimeError("pyedflib is unavailable; raw EDF audit cannot run") from error
    reader = pyedflib.EdfReader(str(path))
    try:
        labels = [_normalize_label(label) for label in reader.getSignalLabels()]
        missing = sorted(
            electrode
            for pair in CERIBELL8_ELECTRODE_PAIRS
            for electrode in pair
            if electrode not in labels
        )
        if missing:
            return [], sorted(set(missing)), float(reader.getFileDuration())
        indices = {electrode: labels.index(electrode) for pair in CERIBELL8_ELECTRODE_PAIRS for electrode in pair}
        source = {}
        saturated = {}
        rates = {}
        for electrode, index in indices.items():
            scale = _scale_to_uv(reader.getPhysicalDimension(index))
            source[electrode] = np.asarray(reader.readSignal(index), dtype=np.float64) * scale
            digital = np.asarray(reader.readSignal(index, digital=True))
            digital_min = reader.getDigitalMinimum(index)
            digital_max = reader.getDigitalMaximum(index)
            saturated[electrode] = (digital == digital_min) | (digital == digital_max)
            rates[electrode] = float(reader.getSampleFrequency(index))
        rows = []
        for channel, (left, right) in zip(CERIBELL8_CHANNELS, CERIBELL8_ELECTRODE_PAIRS):
            if source[left].size != source[right].size or rates[left] != rates[right]:
                raise ValueError(f"source electrodes for {channel} are not aligned in {path}")
            values = source[left] - source[right]
            centered = values - np.median(values)
            finite = np.isfinite(values)
            rows.append(
                {
                    "channel": channel,
                    "source_sampling_rate_hz": rates[left],
                    "source_samples": values.size,
                    "resampled_samples_expected": int(round(values.size * TARGET_RATE_HZ / rates[left])),
                    "finite_samples": int(finite.sum()),
                    "min_uv": _safe_float(np.min(values[finite])) if finite.any() else None,
                    "p1_uv": _percentile(values[finite], 1),
                    "p5_uv": _percentile(values[finite], 5),
                    "median_uv": _percentile(values[finite], 50),
                    "p95_uv": _percentile(values[finite], 95),
                    "p99_uv": _percentile(values[finite], 99),
                    "max_uv": _safe_float(np.max(values[finite])) if finite.any() else None,
                    "rms_centered_uv": _safe_float(np.sqrt(np.mean(np.square(centered[finite])))) if finite.any() else None,
                    "robust_range_p95_p5_uv": (
                        _safe_float(np.percentile(values[finite], 95) - np.percentile(values[finite], 5))
                        if finite.any()
                        else None
                    ),
                    "zero_ratio": _safe_float(np.mean(values == 0)),
                    "absolute_over_1000uv_ratio": _safe_float(np.mean(np.abs(centered) > 1000.0)),
                    "source_saturation_ratio": _safe_float(np.mean(saturated[left] | saturated[right])),
                }
            )
        return rows, [], float(reader.getFileDuration())
    finally:
        reader.close()


def _audit_raw(records_by_patient, patients, data_root):
    signal_rows = []
    annotation_rows = []
    failures = []
    for patient in patients:
        for record in records_by_patient[patient]:
            if int(record["positive_windows"]) <= 0:
                continue
            edf_path = Path(data_root) / Path(record["edf_relative_path"])
            csv_bi_path = edf_path.with_suffix(".csv_bi")
            try:
                channel_rows, missing, edf_duration = _raw_record_audit(edf_path)
                for row in channel_rows:
                    signal_rows.append(
                        {
                            "patient_id": patient,
                            "record_id": record["record_id"],
                            "edf_relative_path": record["edf_relative_path"],
                            "missing_electrodes": _json_cell(missing),
                            **row,
                        }
                    )
                if missing:
                    failures.append(
                        {
                            "patient_id": patient,
                            "record_id": record["record_id"],
                            "stage": "edf_channels",
                            "error": f"missing electrodes: {missing}",
                        }
                    )
                annotations, annotation_audit = read_binary_annotations(csv_bi_path, edf_duration)
                for start, stop, label in annotations:
                    if label != "seiz":
                        continue
                    annotation_rows.append(
                        {
                            "patient_id": patient,
                            "record_id": record["record_id"],
                            "edf_relative_path": record["edf_relative_path"],
                            "start_seconds": start,
                            "stop_seconds": stop,
                            "duration_seconds": stop - start,
                            "edf_duration_seconds": edf_duration,
                            "coverage_fraction": (stop - start) / edf_duration,
                            "covers_full_record": bool(
                                start <= 1e-6 and stop >= edf_duration - 1e-6
                            ),
                            "covers_at_least_99_percent": bool(
                                (stop - start) / edf_duration >= 0.99
                            ),
                            "clipped_annotation_rows_in_record": annotation_audit["clipped_annotation_rows"],
                        }
                    )
            except Exception as error:
                failures.append(
                    {
                        "patient_id": patient,
                        "record_id": record["record_id"],
                        "stage": "raw_record",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
    return signal_rows, annotation_rows, failures


def _raw_patient_summary(signal_rows, annotation_rows, patients):
    signal_groups = defaultdict(list)
    annotation_groups = defaultdict(list)
    for row in signal_rows:
        signal_groups[row["patient_id"]].append(row)
    for row in annotation_rows:
        annotation_groups[row["patient_id"]].append(row)
    summaries = []
    for patient in patients:
        signals = signal_groups[patient]
        annotations = annotation_groups[patient]
        if not signals and not annotations:
            continue
        robust_ranges = np.asarray(
            [float(row["robust_range_p95_p5_uv"]) for row in signals], dtype=float
        )
        rms_values = np.asarray(
            [float(row["rms_centered_uv"]) for row in signals], dtype=float
        )
        durations = np.asarray(
            [float(row["duration_seconds"]) for row in annotations], dtype=float
        )
        summaries.append(
            {
                "patient_id": patient,
                "raw_records": len({row["record_id"] for row in signals}),
                "channel_record_rows": len(signals),
                "raw_annotation_events": len(annotations),
                "near_full_record_annotation_events": sum(
                    bool(row["covers_at_least_99_percent"]) for row in annotations
                ),
                "annotation_duration_p50_seconds": _percentile(durations, 50),
                "robust_range_median_uv": _percentile(robust_ranges, 50),
                "robust_range_max_uv": (
                    _safe_float(robust_ranges.max()) if robust_ranges.size else None
                ),
                "rms_median_uv": _percentile(rms_values, 50),
                "rms_max_uv": _safe_float(rms_values.max()) if rms_values.size else None,
                "maximum_absolute_over_1000uv_ratio": (
                    max(float(row["absolute_over_1000uv_ratio"]) for row in signals)
                    if signals
                    else None
                ),
                "maximum_source_saturation_ratio": (
                    max(float(row["source_saturation_ratio"]) for row in signals)
                    if signals
                    else None
                ),
                "maximum_zero_ratio": (
                    max(float(row["zero_ratio"]) for row in signals) if signals else None
                ),
                "nonfinite_samples": sum(
                    int(row["source_samples"]) - int(row["finite_samples"])
                    for row in signals
                ),
            }
        )
    return summaries


def _patient_summary_rows(profiles, targets, references, split_audit, event_rows):
    split_lookup = {
        patient: split_name
        for split_name in ("train", "validation", "test")
        for patient in split_audit[split_name]["patient_ids"]
    }
    detected = Counter()
    diagnosis_events = Counter()
    diagnosis_counts = defaultdict(Counter)
    event_durations = defaultdict(list)
    for row in event_rows:
        patient = row["patient_id"]
        diagnosis_events[patient] += 1
        diagnosis_counts[patient][row.get("diagnosis", "unknown")] += 1
        event_durations[patient].append(float(row["event_duration_seconds"]))
        onset_match = row.get("onset_match", row.get("start_matched", ""))
        detected[patient] += int(str(onset_match).lower() in {"1", "true"})
    rows = []
    for patient in list(targets) + list(references):
        profile = profiles[patient]
        rows.append(
            {
                "patient_id": patient,
                "role": "target" if patient in targets else "reference",
                "split": split_lookup.get(patient, "unknown"),
                **{key: value for key, value in profile.items() if not isinstance(value, dict)},
                "montage_counts": _json_cell(profile["montage_counts"]),
                "sampling_rate_counts": _json_cell(profile["sampling_rate_counts"]),
                "diagnosis_table_events": diagnosis_events.get(patient, 0),
                "diagnosis_table_detected_events": detected.get(patient, 0),
                "diagnosis_counts": _json_cell(dict(sorted(diagnosis_counts[patient].items()))),
                "event_duration_p1_seconds": _percentile(event_durations[patient], 1),
                "event_duration_p50_seconds": _percentile(event_durations[patient], 50),
                "event_duration_p99_seconds": _percentile(event_durations[patient], 99),
            }
        )
    return rows


def _render_report(
    summary,
    patient_rows,
    shift_summaries,
    separation_summaries,
    model_weighted_summaries,
    raw_patient_summaries,
    raw_annotation_rows,
    raw_failures,
):
    lines = [
        "# TUEP 患者级数据与特征分布审计",
        "",
        "## 审计边界",
        "",
        "本报告是冻结测试集上的诊断性审计，不用于阈值选择、模型重训或参数调优。",
        "460 维特征由冻结的 80 维窗口按原 2/5 秒因果统计与空间统计公式逐记录重算。",
        "",
        "## 已证实事实",
        "",
    ]
    for row in patient_rows:
        if row["role"] != "target":
            continue
        lines.append(
            f"- `{row['patient_id']}`：{row['records']} 条记录，"
            f"{row['windowized_seizure_events']} 个窗口化事件，"
            f"{row['positive_windows']} 个正窗口（每事件 "
            f"{row['positive_windows_per_event']:.2f} 窗口）；诊断表检出 "
            f"{row['diagnosis_table_detected_events']}/{row['diagnosis_table_events']} 个事件。"
        )
    lines.extend(["", "## 特征分布偏移", ""])
    for row in shift_summaries:
        lines.append(
            f"- `{row['patient_id']}` {row['feature_dimension']} 维正类相对训练正类："
            f"|z| 中位数 {row['median_absolute_z_shift']:.3f}，"
            f"P95 {row['p95_absolute_z_shift']:.3f}，"
            f"|z|>=2 的特征 {row['features_abs_z_ge_2']} 个。"
        )
    lines.extend(["", "## 患者内正负类可分性", ""])
    for row in separation_summaries:
        lines.append(
            f"- `{row['patient_id']}` {row['feature_dimension']} 维："
            f"正负类标准化差异 |d| 中位数 "
            f"{row['median_absolute_positive_negative_difference']:.3f}，"
            f"P95 {row['p95_absolute_positive_negative_difference']:.3f}，"
            f"|d|>=1 的特征 {row['features_absolute_difference_ge_1']} 个。"
        )
    lines.extend(["", "## 模型重要性与患者可分性", ""])
    for row in model_weighted_summaries:
        lines.append(
            f"- `{row['patient_id']}` {row['model']}：重要性加权训练偏移 "
            f"{row['importance_weighted_absolute_train_shift']:.3f}，"
            f"重要性加权患者内正负差异 "
            f"{row['importance_weighted_absolute_positive_negative_difference']:.3f}。"
        )
    lines.extend(["", "## 原始数据复核", ""])
    if summary["raw_audit_status"] == "completed":
        near_full_record = sum(
            bool(row["covers_at_least_99_percent"]) for row in raw_annotation_rows
        )
        lines.append(
            f"已读取发作记录的 EDF 与 CSV_BI；发现 {near_full_record} 条覆盖记录时长至少 99% 的发作标注。"
        )
        for row in raw_patient_summaries:
            lines.append(
                f"- `{row['patient_id']}`：稳健幅值范围中位数 "
                f"{row['robust_range_median_uv']:.2f} uV、最大 {row['robust_range_max_uv']:.2f} uV；"
                f"源电极最大饱和比例 {row['maximum_source_saturation_ratio']:.6f}。"
            )
    else:
        lines.append(
            "原始 EDF/CSV_BI 复核未完成，相关导联缺失、幅值异常和整段标注仍属于待验证项。"
        )
    if raw_failures:
        lines.append(f"原始数据审计失败记录数：{len(raw_failures)}，详见 `raw_audit_failures.csv`。")
    lines.extend(
        [
            "",
            "## 结论边界",
            "",
            "特征偏移可证明患者正类窗口与训练正类分布不同，但单凭分布偏移不能证明其生理或采集根因。",
            "原始信号、标注语义和发作类型核查完成前，不把患者级差异表述为确定根因。",
            "本次结果不构成临床可用性声明。",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    args = _parse_args()
    if args.references_per_target <= 0 or args.percentile_sample_limit <= 0:
        raise ValueError("reference and percentile limits must be positive")
    audit = _load_json(args.audit)
    split_audit = _load_json(args.split_audit)
    targets = tuple(args.targets)
    profiles, records_by_patient = _patient_profiles(audit)
    train_positive = tuple(split_audit["train"]["positive_patient_ids"])
    references, reference_rows = _select_references(
        targets, train_positive, profiles, args.references_per_target
    )
    print(f"selected reference patients: {references}")
    finalized, specs = _audit_features(
        args.base_npz,
        audit["records"],
        profiles,
        targets,
        references,
        train_positive,
        args.percentile_sample_limit,
    )
    event_rows = _event_diagnosis_rows(args.event_diagnosis, set(targets))
    patient_rows = _patient_summary_rows(
        profiles, targets, references, split_audit, event_rows
    )
    feature_rows_80 = _feature_rows(finalized, specs, 80)
    feature_rows_460 = _feature_rows(finalized, specs, 460)
    shifts_80, shift_summary_80 = _shift_rows(finalized, targets, 80)
    shifts_460, shift_summary_460 = _shift_rows(finalized, targets, 460)
    separation_80, separation_summary_80 = _within_patient_separation(
        finalized, targets, 80
    )
    separation_460, separation_summary_460 = _within_patient_separation(
        finalized, targets, 460
    )
    channel_rows = _channel_shift_rows(shifts_80)
    candidate_importance = _model_feature_importance(
        args.candidate_model, _feature_names_80()
    )
    confirmation_importance = _model_feature_importance(
        args.confirmation_model, _feature_names_460()
    )
    model_weighted_summary = _importance_weighted_patient_summary(
        targets,
        "candidate_model",
        80,
        candidate_importance,
        shifts_80,
        separation_80,
    ) + _importance_weighted_patient_summary(
        targets,
        "confirmation_model",
        460,
        confirmation_importance,
        shifts_460,
        separation_460,
    )

    data_root = args.data_root or Path(audit["data_root"])
    raw_signal_rows = []
    raw_annotation_rows = []
    raw_failures = []
    raw_status = "skipped"
    if not args.skip_raw:
        raw_patients = list(targets)
        if args.raw_scope == "selected":
            raw_patients.extend(references)
        raw_signal_rows, raw_annotation_rows, raw_failures = _audit_raw(
            records_by_patient, raw_patients, data_root
        )
        raw_status = "completed" if not raw_failures else "partial"
    raw_patient_summaries = _raw_patient_summary(
        raw_signal_rows, raw_annotation_rows, targets
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "patient_summary.csv", patient_rows)
    _write_csv(args.output_dir / "reference_matches.csv", reference_rows)
    _write_csv(args.output_dir / "feature_distribution_80.csv", feature_rows_80)
    _write_csv(args.output_dir / "feature_distribution_460.csv", feature_rows_460)
    _write_csv(args.output_dir / "feature_shift_80.csv", shifts_80)
    _write_csv(args.output_dir / "feature_shift_460.csv", shifts_460)
    _write_csv(args.output_dir / "within_patient_separation_80.csv", separation_80)
    _write_csv(args.output_dir / "within_patient_separation_460.csv", separation_460)
    _write_csv(args.output_dir / "candidate_feature_importance.csv", candidate_importance)
    _write_csv(
        args.output_dir / "confirmation_feature_importance.csv", confirmation_importance
    )
    _write_csv(
        args.output_dir / "model_weighted_patient_summary.csv", model_weighted_summary
    )
    _write_csv(args.output_dir / "channel_shift_80.csv", channel_rows)
    _write_csv(args.output_dir / "event_diagnosis_extract.csv", event_rows)
    _write_csv(
        args.output_dir / "raw_signal_summary.csv",
        raw_signal_rows,
        fieldnames=(
            list(raw_signal_rows[0])
            if raw_signal_rows
            else ["patient_id", "record_id", "edf_relative_path", "channel"]
        ),
    )
    _write_csv(
        args.output_dir / "raw_annotation_events.csv",
        raw_annotation_rows,
        fieldnames=(
            list(raw_annotation_rows[0])
            if raw_annotation_rows
            else ["patient_id", "record_id", "start_seconds", "stop_seconds", "duration_seconds"]
        ),
    )
    _write_csv(
        args.output_dir / "raw_audit_failures.csv",
        raw_failures,
        fieldnames=(
            list(raw_failures[0])
            if raw_failures
            else ["patient_id", "record_id", "stage", "error"]
        ),
    )
    _write_csv(
        args.output_dir / "raw_patient_summary.csv",
        raw_patient_summaries,
        fieldnames=(
            list(raw_patient_summaries[0])
            if raw_patient_summaries
            else ["patient_id", "raw_records", "raw_annotation_events"]
        ),
    )
    summary = {
        "audit_type": "diagnostic_only_no_test_tuning",
        "targets": list(targets),
        "reference_patients": references,
        "reference_selection": "metadata-only standardized nearest profiles",
        "train_positive_patients": list(train_positive),
        "base_npz": str(args.base_npz.resolve()),
        "base_feature_schema_id": audit["feature_schema_id"],
        "enhanced_feature_schema_id": "ceribell8_temporal_spatial460_v1",
        "enhanced_rebuild": "deterministic per-record 2s/5s causal mean/std plus spatial summaries",
        "feature_windows_verified": sum(int(record["windows"]) for record in audit["records"]),
        "raw_data_root": str(data_root),
        "raw_audit_status": raw_status,
        "raw_signal_rows": len(raw_signal_rows),
        "raw_annotation_events": len(raw_annotation_rows),
        "raw_failures": len(raw_failures),
        "raw_patient_summary": raw_patient_summaries,
        "shift_summary": shift_summary_80 + shift_summary_460,
        "within_patient_separation_summary": (
            separation_summary_80 + separation_summary_460
        ),
        "model_weighted_patient_summary": model_weighted_summary,
        "limitations": [
            "percentiles use deterministic stride sampling when a group exceeds the sample limit",
            "feature shift is evidence of distribution difference, not proof of physiological cause",
            "test data is used only for post-hoc diagnosis and not for parameter selection",
        ],
    }
    (args.output_dir / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "patient_distribution_audit.md").write_text(
        _render_report(
            summary,
            patient_rows,
            shift_summary_80 + shift_summary_460,
            separation_summary_80 + separation_summary_460,
            model_weighted_summary,
            raw_patient_summaries,
            raw_annotation_rows,
            raw_failures,
        ),
        encoding="utf-8-sig",
    )
    print(f"saved patient audit to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
