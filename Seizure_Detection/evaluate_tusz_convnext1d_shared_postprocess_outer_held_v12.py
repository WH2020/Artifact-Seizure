"""One-shot outer-held confirmation of the frozen v11 dual-ConvNeXt route.

The prediction phase scores and durably seals every outer-held decision before
the train-event CSV is opened.  The thresholds and causal postprocessing are
copied verbatim from v11 and are never searched on this partition.  Fold 0 is
not read or scored.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import time
from typing import Mapping, Sequence
import uuid

import numpy as np
import torch

from Seizure_Detection import benchmark_tusz_convnext1d_dual_checkpoint_or_v10 as benchmark
from Seizure_Detection import evaluate_tusz_convnext1d_dual_checkpoint_or_fold3_v10 as v10_or
from Seizure_Detection import evaluate_tusz_convnext1d_shared_postprocess_fold3_v11 as v11
from Seizure_Detection import train_tusz_convnext1d_duration_hard_negative_fold3_v10 as v10
from Seizure_Detection import train_tusz_convnext1d_duration_recall_fold3_ablation_v9 as v9
from Seizure_Detection.optimized_pipeline.convnext1d_dual_checkpoint_or_v10 import (
    fuse_dual_checkpoint_or_v10,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    evaluate_timeline_partition,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    score_records_dense_streaming,
)


SCOPE = "train_outer_held_one_shot_dual_convnext_shared_postprocess_v12"
PREDICTION_RECEIPT_SCHEMA = "convnext1d_outer_held_prediction_receipt_v12"
V11_MANIFEST_SHA256 = "ab5e626123acb3150cd7f300f63df6ffe41dce73628b4847228730de3f563184"
V11_RESULT_SHA256 = "f0d649e71c23c4a073dd88b1ea7f3d8c598610b92454b7ae105a0e092697a7d0"
FALSE_ALARMS_PER_HOUR_BUDGET = 5.6
MAXIMUM_DUTY_CYCLE = 0.10
MINIMUM_OVERALL_SENSITIVITY = 0.18983957219251338
MINIMUM_GT10_SENSITIVITY = 0.23986486486486486
EXPECTED_OUTER_PATIENTS = 19
EXPECTED_OUTER_RECORDS = 262
EXPECTED_OUTER_ROWS = 165643
PARAMETER_COUNT = 60866
CHUNK_SECONDS = 60
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024
DEFAULT_OUTPUT = (
    v9.REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "outer_held_dual_or_shared_postprocess_v12_seed46"
)


def build_dry_run_contract() -> dict[str, object]:
    alarm = v11.shared_alarm_config_v11()
    return {
        "schema_version": "convnext1d_outer_held_confirmation_contract_v12",
        "scope": SCOPE,
        "source_split": "train",
        "evaluation_partition": "outer_held_19_patients_one_shot",
        "training_inner_folds": [1, 2],
        "threshold_selection_partition": "inner_fold3_already_consumed_by_v11",
        "sealed_inner_fold": 0,
        "thresholds": asdict(v11.THRESHOLDS),
        "postprocess": {
            "vote_window": alarm.vote_window,
            "votes_required": alarm.votes_required,
            "min_alarm_seconds": alarm.min_alarm_seconds,
            "merge_gap_seconds": alarm.merge_gap_seconds,
            "refractory_seconds": alarm.refractory_seconds,
        },
        "confirmation_gate": {
            "false_alarms_per_hour_maximum": FALSE_ALARMS_PER_HOUR_BUDGET,
            "alarm_duty_cycle_maximum": MAXIMUM_DUTY_CYCLE,
            "overall_sensitivity_minimum": MINIMUM_OVERALL_SENSITIVITY,
            "gt10_sensitivity_minimum": MINIMUM_GT10_SENSITIVITY,
        },
        "v9_manifest_sha256": v10_or.V9_MANIFEST_SHA256,
        "v10_manifest_sha256": v10_or.V10_MANIFEST_SHA256,
        "v11_manifest_sha256": V11_MANIFEST_SHA256,
        "v11_result_sha256": V11_RESULT_SHA256,
        "threshold_search_permitted": False,
        "predictions_must_be_sealed_before_truth": True,
        "rerun_after_truth_permitted": False,
        "strictly_causal": True,
        "future_dependency_samples": 0,
        "backfill_used": False,
        "models": 2,
        "parameter_count": PARAMETER_COUNT,
        "chunk_seconds": CHUNK_SECONDS,
        "candidate_gate_used": False,
        "fold0_accessed": False,
        "dev_eval_accessed": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "transformer_accessed": False,
        "require_guard_present": False,
        "full_nested_oof_completed": False,
        "promotable": False,
    }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _load_v11_reference() -> tuple[dict[str, object], dict[str, object]]:
    manifest = v10_or._load_manifest(
        v11.DEFAULT_OUTPUT,
        V11_MANIFEST_SHA256,
        "convnext1d_shared_postprocess_artifact_v11",
    )
    artifacts = manifest.get("artifacts_sha256")
    result_path = v11.DEFAULT_OUTPUT / "result.json"
    if (
        not isinstance(artifacts, dict)
        or artifacts.get("result.json") != V11_RESULT_SHA256
        or not result_path.is_file()
        or _sha256(result_path) != V11_RESULT_SHA256
    ):
        raise ValueError("v11 result fingerprint mismatch")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    contract = build_dry_run_contract()
    if (
        result.get("schema_version") != "convnext1d_shared_postprocess_result_v11"
        or result.get("selected_thresholds", result.get("search_audit", {}).get("selected_thresholds"))
        != contract["thresholds"]
        or result.get("postprocess") != contract["postprocess"]
        or result.get("fold0_accessed") is not False
        or result.get("outer_held_accessed") is not False
        or result.get("dev_eval_accessed") is not False
        or result.get("promotable") is not False
    ):
        raise ValueError("v11 frozen operating contract mismatch")
    event = result.get("metrics", {}).get("event", {})
    long_event = result.get("gt10_metrics", {})
    if (
        float(event.get("event_sensitivity", -1.0)) != MINIMUM_OVERALL_SENSITIVITY
        or float(long_event.get("event_sensitivity", -1.0)) != MINIMUM_GT10_SENSITIVITY
    ):
        raise ValueError("v11 reference sensitivity drift")
    return manifest, result


def _expected_partition_axis(
    store: object,
    *,
    patient_codes: set[int],
    record_codes: set[int],
) -> tuple[np.ndarray, tuple[int, ...]]:
    if not patient_codes or not record_codes:
        raise ValueError("outer partition universe must be nonempty")
    selected = [
        record
        for record in store.records
        if int(record["patient_code"]) in patient_codes
    ]
    observed_patients = {int(record["patient_code"]) for record in selected}
    observed_records = {int(record["record_code"]) for record in selected}
    if observed_patients != patient_codes or observed_records != record_codes:
        raise ValueError("outer partition record universe disagrees with route")
    ordered_records = tuple(int(record["record_code"]) for record in selected)
    rows: list[np.ndarray] = []
    for record in selected:
        start = int(record["row_start"])
        stop = int(record["row_stop"])
        if start < 0 or stop <= start:
            raise ValueError("outer partition contains an invalid record axis")
        rows.append(np.arange(start, stop, dtype=np.int64))
    axis = np.concatenate(rows)
    if axis.ndim != 1 or axis.size == 0 or np.any(np.diff(axis) <= 0):
        raise ValueError("outer partition axis is empty or nonmonotonic")
    return axis, ordered_records


def _authenticate_prediction_receipt(
    path: Path,
    *,
    expected_sha256: str,
    expected_patients: int,
    expected_records: int,
    expected_rows: int,
) -> dict[str, object]:
    if (
        not path.is_file()
        or len(expected_sha256) != 64
        or _sha256(path) != expected_sha256
    ):
        raise ValueError("outer prediction receipt fingerprint mismatch")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if (
        receipt.get("schema_version") != PREDICTION_RECEIPT_SCHEMA
        or receipt.get("scope") != SCOPE
        or receipt.get("source_split") != "train"
        or receipt.get("prediction_phase_complete") is not True
        or receipt.get("predictions_sealed_before_truth") is not True
        or receipt.get("truth_opened") is not False
        or int(receipt.get("outer_held_patients", -1)) != expected_patients
        or int(receipt.get("outer_held_records", -1)) != expected_records
        or int(receipt.get("timeline_rows", -1)) != expected_rows
    ):
        raise ValueError("outer prediction receipt contract mismatch")
    return receipt


def _load_outer_truth(
    path: Path,
    *,
    expected_sha256: str,
    outer_patients: set[str],
    outer_records: Sequence[Mapping[str, object]],
    prediction_receipt_path: Path,
    expected_prediction_receipt_sha256: str,
    expected_prediction_rows: int,
) -> tuple[list[v9.Interval], dict[str, object]]:
    """Open train truth only after authenticating the sealed prediction receipt."""

    receipt = _authenticate_prediction_receipt(
        prediction_receipt_path,
        expected_sha256=expected_prediction_receipt_sha256,
        expected_patients=len(outer_patients),
        expected_records=len(outer_records),
        expected_rows=expected_prediction_rows,
    )
    before = (path.stat().st_size, path.stat().st_mtime_ns)
    source_bytes = path.read_bytes()
    actual_sha = hashlib.sha256(source_bytes).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError("train event truth fingerprint mismatch")
    record_meta = {
        str(record["record_id"]): (
            str(record["patient_id"]),
            int(record["record_code"]),
            float(record["duration_seconds"]),
        )
        for record in outer_records
    }
    if (
        not outer_patients
        or len(record_meta) != len(outer_records)
        or {patient for patient, _code, _duration in record_meta.values()} != outer_patients
        or any(
            not math.isfinite(duration) or duration <= 0
            for _patient, _code, duration in record_meta.values()
        )
    ):
        raise ValueError("outer truth identity universe is invalid")
    selected: list[tuple[str, int, float, float]] = []
    skipped_rows = 0
    with io.StringIO(source_bytes.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != v9.TRAIN_EVENT_COLUMNS:
            raise ValueError("train event truth columns drifted")
        for line_number, row in enumerate(reader, start=2):
            if row.get("split") != "train":
                raise ValueError("event truth contains a non-train row")
            patient = str(row.get("patient_id", ""))
            if patient not in outer_patients:
                skipped_rows += 1
                continue
            record_id = str(row.get("record_id", ""))
            meta = record_meta.get(record_id)
            if meta is None or meta[0] != patient:
                raise ValueError(f"outer event row {line_number} escaped its record universe")
            try:
                ordinal = int(row["event_ordinal"])
                start = float(row["start_seconds"])
                stop = float(row["stop_seconds"])
                stated_duration = float(row["duration_seconds"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"outer event row {line_number} is invalid") from error
            if (
                ordinal < 1
                or not np.isfinite([start, stop, stated_duration]).all()
                or start < 0
                or stop <= start
                or stop > meta[2] + 1e-9
                or abs((stop - start) - stated_duration) > 1e-6
            ):
                raise ValueError(f"outer event row {line_number} has an invalid interval")
            selected.append((record_id, ordinal, start, stop))
    if not selected or skipped_rows <= 0:
        raise ValueError("outer event selection is empty or did not seal other partitions")
    keys = {(record, ordinal) for record, ordinal, _start, _stop in selected}
    if len(keys) != len(selected):
        raise ValueError("outer event ordinals are duplicated")
    ordinals: dict[str, list[int]] = {}
    for record, ordinal, _start, _stop in selected:
        ordinals.setdefault(record, []).append(ordinal)
    if any(
        sorted(values) != list(range(1, len(values) + 1))
        for values in ordinals.values()
    ):
        raise ValueError("outer event ordinals are not contiguous")
    selected.sort(key=lambda value: (value[0], value[2], value[3], value[1]))
    merged_raw: list[v9.Interval] = []
    for record, _ordinal, start, stop in selected:
        if (
            merged_raw
            and merged_raw[-1].record_id == record
            and start <= merged_raw[-1].end_seconds
        ):
            previous = merged_raw[-1]
            merged_raw[-1] = v9.Interval(
                record, previous.start_seconds, max(previous.end_seconds, stop)
            )
        else:
            merged_raw.append(v9.Interval(record, start, stop))
    events = [
        v9.Interval(
            str(record_meta[event.record_id][1]),
            event.start_seconds,
            event.end_seconds,
        )
        for event in merged_raw
    ]
    after = (path.stat().st_size, path.stat().st_mtime_ns)
    if after != before or _sha256(path) != actual_sha:
        raise ValueError("train event truth changed during outer selection")
    return events, {
        "source_sha256": actual_sha,
        "prediction_receipt_sha256": expected_prediction_receipt_sha256,
        "predictions_sealed_before_truth": bool(
            receipt["predictions_sealed_before_truth"]
        ),
        "selected_patients": len(outer_patients),
        "selected_records": len(outer_records),
        "selected_raw_rows": len(selected),
        "selected_merged_events": len(events),
        "non_outer_rows_skipped_before_numeric_parse": skipped_rows,
        "non_outer_rows_numeric_fields_parsed": 0,
        "fold0_event_intervals_used": 0,
        "fold3_event_intervals_used": 0,
        "outer_held_event_intervals_used": len(events),
    }


def _confirmation_gate(
    metrics: Mapping[str, object],
    long_metrics: Mapping[str, object],
) -> dict[str, object]:
    event = metrics["event"]
    observed = {
        "overall_sensitivity": float(event["event_sensitivity"]),
        "gt10_sensitivity": float(long_metrics["event_sensitivity"]),
        "false_alarms_per_hour": float(event["false_alarms_per_hour"]),
        "alarm_duty_cycle": float(event["alarm_duty_cycle"]),
    }
    if not np.isfinite(list(observed.values())).all():
        raise ValueError("outer confirmation metrics are nonfinite")
    checks = {
        "overall_sensitivity_noninferior": observed["overall_sensitivity"]
        >= MINIMUM_OVERALL_SENSITIVITY,
        "gt10_sensitivity_noninferior": observed["gt10_sensitivity"]
        >= MINIMUM_GT10_SENSITIVITY,
        "false_alarms_per_hour_within_budget": observed["false_alarms_per_hour"]
        <= FALSE_ALARMS_PER_HOUR_BUDGET,
        "alarm_duty_cycle_within_budget": observed["alarm_duty_cycle"]
        <= MAXIMUM_DUTY_CYCLE,
    }
    return {
        "schema_version": "convnext1d_outer_held_confirmation_gate_v12",
        "thresholds": {
            "overall_sensitivity_minimum": MINIMUM_OVERALL_SENSITIVITY,
            "gt10_sensitivity_minimum": MINIMUM_GT10_SENSITIVITY,
            "false_alarms_per_hour_maximum": FALSE_ALARMS_PER_HOUR_BUDGET,
            "alarm_duty_cycle_maximum": MAXIMUM_DUTY_CYCLE,
        },
        "observed": observed,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _refuse_reuse_after_truth(output: Path) -> None:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite outer-held result: {output}")
    uncertain = list(output.parent.glob(output.name + ".building-*"))
    if uncertain:
        raise RuntimeError("outer-held run has an unresolved staging directory")
    for failed in output.parent.glob(output.name + ".FAILED-*"):
        failure_path = failed / "failure.json"
        try:
            failure = json.loads(failure_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as error:
            raise RuntimeError(
                "outer-held run has an unauditable prior failure; holdout may already be consumed"
            ) from error
        if failure.get("outer_truth_opened") is True:
            raise RuntimeError("outer-held truth was already consumed; rerun is forbidden")


def _runtime() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
    }


def preflight(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    _refuse_reuse_after_truth(output)
    _v11_manifest, _v11_result = _load_v11_reference()
    v9_manifest = v10_or._load_manifest(
        v9.DEFAULT_OUTPUT,
        v10_or.V9_MANIFEST_SHA256,
        "convnext1d_duration_recall_artifact_v9",
    )
    v10_manifest = v10_or._load_manifest(
        v10.DEFAULT_OUTPUT,
        v10_or.V10_MANIFEST_SHA256,
        "convnext1d_duration_hard_negative_artifact_v10",
    )
    benchmark._authenticated_checkpoint(
        v9.DEFAULT_OUTPUT, v9_manifest, "baseline_model_state.pt"
    )
    benchmark._authenticated_checkpoint(
        v10.DEFAULT_OUTPUT, v10_manifest, "model_state.pt"
    )
    store = None
    try:
        store, _patient_codes, route, *_unused = v9._prepare_plans()
        expected_rows, expected_records = _expected_partition_axis(
            store,
            patient_codes=set(route.outer_held_codes),
            record_codes=set(route.outer_held_record_codes),
        )
        if (
            len(route.outer_held_patients) != EXPECTED_OUTER_PATIENTS
            or len(expected_records) != EXPECTED_OUTER_RECORDS
            or expected_rows.size != EXPECTED_OUTER_ROWS
            or set(route.outer_held_codes) & set(route.sealed_fold0_codes)
            or set(route.outer_held_record_codes) & set(route.sealed_fold0_record_codes)
        ):
            raise RuntimeError("outer-held route cardinality or isolation drift")
        return {
            "schema_version": "convnext1d_outer_held_preflight_v12",
            "contract": build_dry_run_contract(),
            "outer_held_patients": len(route.outer_held_patients),
            "outer_held_records": len(expected_records),
            "timeline_rows": int(expected_rows.size),
            "timeline_hours": float(expected_rows.size / 3600.0),
            "row_axis_sha256": hashlib.sha256(expected_rows.tobytes()).hexdigest(),
            "record_axis_sha256": _canonical_sha256(expected_records),
            "fold0_overlap_patients": 0,
            "fold0_overlap_records": 0,
            "outer_waveforms_opened": False,
            "outer_truth_opened": False,
        }
    finally:
        if store is not None:
            store.close()


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    _refuse_reuse_after_truth(output)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    phase = "initializing"
    store = None
    source = None
    original_packed_loader = v9.source_loader.load_packed_signal_source
    outer_truth_opened = False
    predictions_sealed = False
    monitor = None
    try:
        phase = "authenticating_frozen_inputs"
        _v11_manifest, v11_result = _load_v11_reference()
        v9_manifest = v10_or._load_manifest(
            v9.DEFAULT_OUTPUT,
            v10_or.V9_MANIFEST_SHA256,
            "convnext1d_duration_recall_artifact_v9",
        )
        v10_manifest = v10_or._load_manifest(
            v10.DEFAULT_OUTPUT,
            v10_or.V10_MANIFEST_SHA256,
            "convnext1d_duration_hard_negative_artifact_v10",
        )
        baseline_checkpoint = benchmark._authenticated_checkpoint(
            v9.DEFAULT_OUTPUT, v9_manifest, "baseline_model_state.pt"
        )
        duration_checkpoint = benchmark._authenticated_checkpoint(
            v10.DEFAULT_OUTPUT, v10_manifest, "model_state.pt"
        )
        store, patient_codes, route, *_unused = v9._prepare_plans()
        expected_rows, expected_records = _expected_partition_axis(
            store,
            patient_codes=set(route.outer_held_codes),
            record_codes=set(route.outer_held_record_codes),
        )
        outer_records = [
            record
            for record in store.records
            if int(record["record_code"]) in route.outer_held_record_codes
        ]
        if (
            len(route.outer_held_patients) != EXPECTED_OUTER_PATIENTS
            or len(outer_records) != EXPECTED_OUTER_RECORDS
            or len(expected_records) != EXPECTED_OUTER_RECORDS
            or expected_rows.size != EXPECTED_OUTER_ROWS
            or set(route.outer_held_codes) & set(route.sealed_fold0_codes)
            or set(route.outer_held_record_codes) & set(route.sealed_fold0_record_codes)
        ):
            raise RuntimeError("outer-held route cardinality or isolation drift")
        _progress(
            "outer_pretruth_inputs_authenticated",
            patients=len(route.outer_held_patients),
            records=len(outer_records),
            rows=int(expected_rows.size),
            fold0_accessed=False,
            truth_opened=False,
        )

        phase = "loading_waveform_source"
        v9.source_loader.load_packed_signal_source = (
            v9.load_packed_signal_source_focal_compat_v1
        )
        source, source_evidence = v9.source_loader.load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=v9.balanced.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=v9.balanced.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=v9.balanced.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=v9.balanced.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        baseline_model = benchmark._load_model(baseline_checkpoint)
        duration_model = benchmark._load_model(duration_checkpoint)
        parameter_count = sum(value.numel() for value in baseline_model.parameters()) + sum(
            value.numel() for value in duration_model.parameters()
        )
        if parameter_count != PARAMETER_COUNT:
            raise RuntimeError("outer-held dual model parameter count drift")

        phase = "scoring_outer_waveforms"
        gc.collect()
        monitor = v9.source_contract._PeakRSSMonitor()
        monitor.__enter__()
        scoring_started = time.perf_counter()
        baseline_started = time.perf_counter()
        baseline = score_records_dense_streaming(
            baseline_model,
            store,
            set(route.outer_held_codes),
            source,
            chunk_seconds=CHUNK_SECONDS,
        )
        baseline_seconds = time.perf_counter() - baseline_started
        _progress(
            "outer_baseline_scored",
            rows=int(baseline.row_indices.size),
            elapsed_seconds=baseline_seconds,
            truth_opened=False,
        )
        duration_started = time.perf_counter()
        duration = score_records_dense_streaming(
            duration_model,
            store,
            set(route.outer_held_codes),
            source,
            chunk_seconds=CHUNK_SECONDS,
        )
        duration_seconds = time.perf_counter() - duration_started
        scoring_seconds = time.perf_counter() - scoring_started
        resource = monitor.finish()
        monitor = None
        resource.update(
            {
                "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
                "passed": int(resource["sampled_peak_rss_delta_bytes"])
                < HARD_RSS_DELTA_BYTES,
            }
        )
        _progress(
            "outer_duration_scored",
            rows=int(duration.row_indices.size),
            elapsed_seconds=duration_seconds,
            sampled_peak_rss_delta_bytes=resource["sampled_peak_rss_delta_bytes"],
            truth_opened=False,
        )
        for name, score in (("baseline", baseline), ("duration", duration)):
            if (
                not np.array_equal(score.row_indices, expected_rows)
                or score.record_codes != expected_records
                or set(score.patient_codes) != set(route.outer_held_codes)
                or score.future_dependency_samples != 0
            ):
                raise RuntimeError(f"outer-held {name} score axis or causality mismatch")
        if baseline.source_sha256 != duration.source_sha256:
            raise RuntimeError("outer-held source identity differs between checkpoints")
        if resource["passed"] is not True:
            raise RuntimeError("outer-held inference exceeded the pre-truth RSS gate")
        fused = fuse_dual_checkpoint_or_v10(
            baseline.row_indices,
            baseline.probabilities,
            duration.row_indices,
            duration.probabilities,
            config=v11.THRESHOLDS,
        )
        if (
            not np.array_equal(fused.row_indices, expected_rows)
            or fused.audit.get("future_dependency_samples") != 0
        ):
            raise RuntimeError("outer-held fused axis or causality mismatch")

        phase = "sealing_predictions"
        arrays = {
            "row_indices.i64.npy": np.asarray(fused.row_indices, dtype="<i8"),
            "baseline_probabilities.f32.npy": np.asarray(
                baseline.probabilities, dtype="<f4"
            ),
            "duration_probabilities.f32.npy": np.asarray(
                duration.probabilities, dtype="<f4"
            ),
            "decisions.u8.npy": np.asarray(fused.decisions, dtype="u1"),
        }
        for name, values in arrays.items():
            _write_npy(staging / name, values)
        array_hashes = {name: _sha256(staging / name) for name in arrays}
        source_snapshot = source.snapshot()
        prediction_receipt = {
            "schema_version": PREDICTION_RECEIPT_SCHEMA,
            "scope": SCOPE,
            "source_split": "train",
            "prediction_phase_complete": True,
            "predictions_sealed_before_truth": True,
            "truth_opened": False,
            "outer_held_patients": len(route.outer_held_patients),
            "outer_held_records": len(outer_records),
            "timeline_rows": int(expected_rows.size),
            "timeline_hours": float(expected_rows.size / 3600.0),
            "outer_patient_axis_sha256": _canonical_sha256(route.outer_held_patients),
            "outer_patient_code_axis_sha256": _canonical_sha256(
                sorted(route.outer_held_codes)
            ),
            "record_axis_sha256": _canonical_sha256(expected_records),
            "row_axis_sha256": hashlib.sha256(expected_rows.tobytes()).hexdigest(),
            "array_artifacts_sha256": array_hashes,
            "thresholds": asdict(v11.THRESHOLDS),
            "postprocess": build_dry_run_contract()["postprocess"],
            "fusion_audit": dict(fused.audit),
            "future_dependency_samples": 0,
            "source_sha256": baseline.source_sha256,
            "source_evidence": source_evidence,
            "source_snapshot": source_snapshot,
            "checkpoint_sha256": {
                "baseline": _sha256(baseline_checkpoint),
                "duration": _sha256(duration_checkpoint),
            },
            "source_manifests": {
                "v9": v10_or.V9_MANIFEST_SHA256,
                "v10": v10_or.V10_MANIFEST_SHA256,
                "v11": V11_MANIFEST_SHA256,
            },
            "scoring": {
                "chunk_seconds": CHUNK_SECONDS,
                "baseline_seconds": baseline_seconds,
                "duration_seconds": duration_seconds,
                "sequential_seconds": scoring_seconds,
                "sequential_decisions_per_second": float(
                    expected_rows.size / scoring_seconds
                ),
            },
            "parameter_count": parameter_count,
            "resource": resource,
            "fold0_accessed": False,
            "dev_eval_accessed": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "transformer_accessed": False,
        }
        _write_json(staging / "prediction_receipt.json", prediction_receipt)
        prediction_receipt_sha = _sha256(staging / "prediction_receipt.json")
        _authenticate_prediction_receipt(
            staging / "prediction_receipt.json",
            expected_sha256=prediction_receipt_sha,
            expected_patients=EXPECTED_OUTER_PATIENTS,
            expected_records=EXPECTED_OUTER_RECORDS,
            expected_rows=EXPECTED_OUTER_ROWS,
        )
        for name, expected_hash in array_hashes.items():
            if _sha256(staging / name) != expected_hash:
                raise RuntimeError("sealed prediction artifact fingerprint changed")
        predictions_sealed = True
        _progress(
            "outer_predictions_sealed_before_truth",
            prediction_receipt_sha256=prediction_receipt_sha,
            rows=int(expected_rows.size),
            truth_opened=False,
        )

        # Release every waveform-backed object before the first truth access.
        source.close()
        source = None
        v9.source_loader.load_packed_signal_source = original_packed_loader
        del baseline_model, duration_model
        gc.collect()

        phase = "opening_outer_truth_once"
        truth_access_receipt = {
            "schema_version": "convnext1d_outer_truth_access_receipt_v12",
            "scope": SCOPE,
            "prediction_receipt_sha256": prediction_receipt_sha,
            "predictions_sealed_before_truth": True,
            "outer_truth_opened": True,
            "rerun_permitted": False,
            "fold0_accessed": False,
        }
        _write_json(staging / "truth_access_receipt.json", truth_access_receipt)
        outer_truth_opened = True
        _progress(
            "outer_truth_opening_once",
            prediction_receipt_sha256=prediction_receipt_sha,
            fold0_accessed=False,
        )
        events, truth_audit = _load_outer_truth(
            v9.source_contract.DEFAULT_TRAIN_EVENTS,
            expected_sha256=v9.FROZEN_TRAIN_EVENTS_SHA256,
            outer_patients=set(route.outer_held_patients),
            outer_records=outer_records,
            prediction_receipt_path=staging / "prediction_receipt.json",
            expected_prediction_receipt_sha256=prediction_receipt_sha,
            expected_prediction_rows=int(expected_rows.size),
        )

        phase = "evaluating_frozen_operating_point"
        alarm = v11.shared_alarm_config_v11()
        metrics = evaluate_timeline_partition(
            store,
            fused.row_indices,
            fused.decisions.astype(np.float32),
            true_events=events,
            alarm_config=alarm,
            early_detection_tolerance_seconds=v9.EARLY_TOLERANCE_SECONDS,
        )
        baseline_metrics = evaluate_timeline_partition(
            store,
            baseline.row_indices,
            np.asarray(
                baseline.probabilities >= v11.THRESHOLDS.baseline_threshold,
                dtype=np.float32,
            ),
            true_events=events,
            alarm_config=alarm,
            early_detection_tolerance_seconds=v9.EARLY_TOLERANCE_SECONDS,
        )
        duration_metrics = evaluate_timeline_partition(
            store,
            duration.row_indices,
            np.asarray(
                duration.probabilities >= v11.THRESHOLDS.duration_threshold,
                dtype=np.float32,
            ),
            true_events=events,
            alarm_config=alarm,
            early_detection_tolerance_seconds=v9.EARLY_TOLERANCE_SECONDS,
        )
        long_metrics = v9._long_summary(metrics)
        baseline_long = v9._long_summary(baseline_metrics)
        duration_long = v9._long_summary(duration_metrics)
        gate = _confirmation_gate(metrics, long_metrics)
        decision = (
            "outer_held_confirmation_passed_not_full_nested_oof_v12"
            if gate["passed"]
            else "controlled_reject_outer_held_confirmation_failed_v12"
        )
        fold3_event = v11_result["metrics"]["event"]
        fold3_long = v11_result["gt10_metrics"]
        result = {
            "schema_version": "convnext1d_outer_held_confirmation_result_v12",
            "comparison_schema_version": "causal_seizure_confirmation_comparison_v1",
            "scope": SCOPE,
            "source_split": "train",
            "decision": decision,
            "one_shot_confirmation": {
                "accepted": bool(gate["passed"]),
                "thresholds_frozen_before_truth": True,
                "predictions_sealed_before_truth": True,
                "outer_truth_opened_once": True,
                "rerun_permitted": False,
            },
            "formal_acceptance": {
                "accepted": False,
                "reason": "one_outer_held_confirmation_is_not_full_patient_nested_oof",
            },
            "promotable": False,
            "run_contract": build_dry_run_contract(),
            "selected_thresholds": asdict(v11.THRESHOLDS),
            "postprocess": build_dry_run_contract()["postprocess"],
            "confirmation_gate": gate,
            "metrics": metrics,
            "gt10_metrics": long_metrics,
            "patient_distribution": v11._patient_distribution(metrics),
            "component_diagnostics": {
                "baseline": {
                    "threshold": v11.THRESHOLDS.baseline_threshold,
                    "metrics": v11._metric_projection(baseline_metrics),
                    "gt10_metrics": baseline_long,
                },
                "duration_hard_negative": {
                    "threshold": v11.THRESHOLDS.duration_threshold,
                    "metrics": v11._metric_projection(duration_metrics),
                    "gt10_metrics": duration_long,
                },
            },
            "delta_vs_v11_fold3": {
                "event_sensitivity": float(metrics["event"]["event_sensitivity"])
                - float(fold3_event["event_sensitivity"]),
                "gt10_event_sensitivity": float(long_metrics["event_sensitivity"])
                - float(fold3_long["event_sensitivity"]),
                "false_alarms_per_hour": float(
                    metrics["event"]["false_alarms_per_hour"]
                )
                - float(fold3_event["false_alarms_per_hour"]),
                "alarm_duty_cycle": float(metrics["event"]["alarm_duty_cycle"])
                - float(fold3_event["alarm_duty_cycle"]),
            },
            "fusion_audit": dict(fused.audit),
            "truth_audit": truth_audit,
            "prediction_receipt_sha256": prediction_receipt_sha,
            "truth_access_receipt_sha256": _sha256(
                staging / "truth_access_receipt.json"
            ),
            "parameter_count": parameter_count,
            "resource": resource,
            "scoring": prediction_receipt["scoring"],
            "runtime": _runtime(),
            "source_manifests": prediction_receipt["source_manifests"],
            "fold0_accessed": False,
            "outer_held_accessed": True,
            "candidate_gate_used": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "transformer_accessed": False,
            "dev_eval_accessed": False,
            "elapsed_seconds": time.perf_counter() - started,
        }
        _write_json(staging / "result.json", result)
        artifact_names = list(arrays) + [
            "prediction_receipt.json",
            "truth_access_receipt.json",
            "result.json",
        ]
        artifacts = {name: _sha256(staging / name) for name in artifact_names}
        manifest = {
            "schema_version": "convnext1d_outer_held_confirmation_artifact_v12",
            "scope": SCOPE,
            "decision": decision,
            "one_shot_confirmation_accepted": bool(gate["passed"]),
            "formal_acceptance": False,
            "promotable": False,
            "outer_truth_opened": True,
            "rerun_permitted": False,
            "result_sha256": artifacts["result.json"],
            "prediction_receipt_sha256": artifacts["prediction_receipt.json"],
            "artifacts_sha256": artifacts,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "outer_held_confirmation_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=decision,
            event_sensitivity=metrics["event"]["event_sensitivity"],
            gt10_sensitivity=long_metrics["event_sensitivity"],
            false_alarms_per_hour=metrics["event"]["false_alarms_per_hour"],
            alarm_duty_cycle=metrics["event"]["alarm_duty_cycle"],
            confirmation_passed=gate["passed"],
        )
        return result
    except BaseException as error:
        try:
            failure = {
                "schema_version": "convnext1d_outer_held_confirmation_failure_v12",
                "scope": SCOPE,
                "phase": phase,
                "error_type": type(error).__name__,
                "error": str(error),
                "predictions_sealed_before_truth": predictions_sealed,
                "outer_truth_opened": outer_truth_opened,
                "rerun_permitted": not outer_truth_opened,
                "fold0_accessed": False,
            }
            _write_json(staging / "failure.json", failure)
            staging.replace(output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex))
        except BaseException:
            pass
        raise
    finally:
        v9.source_loader.load_packed_signal_source = original_packed_loader
        if monitor is not None:
            monitor.finish()
        if source is not None:
            source.close()
        if store is not None:
            store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.dry_run:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    if args.preflight:
        print(_canonical(preflight(args.output_dir)).decode("utf-8"))
        return 0
    run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
