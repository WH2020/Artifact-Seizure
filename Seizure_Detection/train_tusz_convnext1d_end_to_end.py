"""Independent runner for pure causal ConvNeXt1D full-timeline detection.

The runner never uses XGBoost scores for sampling, model input, or inference.
Smoke outputs are explicitly non-clinical and no checkpoint is written.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import random
import sys
import threading
import time
from typing import Callable, Mapping
import uuid

import numpy as np
import psutil
import torch
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    TimelineSamplingConfig,
    benchmark_dense_scan,
    build_single_outer_sample_plan,
    load_train_timeline_store,
    scan_record_dense,
)


FROZEN_FOLD_MANIFEST_SHA256 = (
    "313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083"
)
FROZEN_TRAIN_AUDIT_SHA256 = (
    "1e4a1062fc137953e8274cab6915eca7462db553b8945d58af943ca00a9aa1c8"
)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def set_deterministic(seed: int, torch_threads: int = 1) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(torch_threads, bool) or not isinstance(torch_threads, int) or torch_threads <= 0:
        raise ValueError("torch_threads must be a positive integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)


class _PeakRssMonitor:
    def __init__(self, process: psutil.Process, interval_seconds: float = 0.005) -> None:
        self.process = process
        self.interval_seconds = interval_seconds
        self.peak = int(process.memory_info().rss)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self.peak = max(self.peak, int(self.process.memory_info().rss))
            except (psutil.Error, OSError):
                return

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            raise RuntimeError("RSS monitor thread did not stop")
        self.peak = max(self.peak, int(self.process.memory_info().rss))
        return self.peak


def run_synthetic_smoke(seed: int = 42) -> dict[str, object]:
    set_deterministic(seed, 1)
    config = EndToEndConvNeXtConfig(
        width=4,
        depths=(1,),
        expansion=2,
        history_seconds=30,
        chunk_seconds=2,
    )
    model = CausalConvNeXt1DEndToEnd(config)
    initial_sha = _model_sha256(model)
    generator = torch.Generator().manual_seed(seed + 1)
    signal = torch.randn(2, 8, 6 * 50, generator=generator)
    labels = torch.zeros(2, 6)
    labels[:, 2:4] = 1.0
    signal[:, 0, 2 * 50 : 4 * 50] += 2.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)
    losses: list[float] = []
    model.train()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_logits_1hz(signal)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    final_sha = _model_sha256(model)
    model.eval()
    changed = signal.clone()
    changed[:, :, 5 * 50 :] *= -100.0
    with torch.no_grad():
        before = model.forward_logits_1hz(signal)[:, :5]
        after = model.forward_logits_1hz(changed)[:, :5]
    causal_equal = bool(torch.equal(before, after))
    if not causal_equal or not all(np.isfinite(losses)) or initial_sha == final_sha:
        raise RuntimeError("synthetic end-to-end smoke failed")
    return {
        "schema_version": "convnext1d_end_to_end_synthetic_smoke_v1",
        "scope": "synthetic_non_promotable",
        "source_split": "synthetic",
        "promotable": False,
        "candidate_gate_used": False,
        "xgboost_role": "baseline_only_not_model_input_or_gate",
        "tcn_comparison_status": "not_accessed_parallel_boundary",
        "initial_model_sha256": initial_sha,
        "final_model_sha256": final_sha,
        "losses": losses,
        "future_perturbation_exactly_equal": causal_equal,
        "decision_outputs": 12,
        "clinical_metrics_emitted": False,
        "checkpoint_written": False,
        "acceptance_conclusion": "smoke_passed_not_clinical_evidence",
    }


def run_resource_smoke(
    *,
    seed: int = 42,
    seconds: int = 300,
    chunk_seconds: int = 10,
    torch_threads: int = 4,
    max_rss_delta_bytes: int = 512 * 1024 * 1024,
    max_parameters: int = 250_000,
    max_activation_bytes: int = 256 * 1024 * 1024,
) -> dict[str, object]:
    set_deterministic(seed, torch_threads)
    process = psutil.Process()
    gc.collect()
    rss_start = int(process.memory_info().rss)
    monitor = _PeakRssMonitor(process)
    monitor.start()
    model = CausalConvNeXt1DEndToEnd(
        EndToEndConvNeXtConfig(chunk_seconds=chunk_seconds)
    )
    initial_sha = _model_sha256(model)
    try:
        dense = benchmark_dense_scan(
            model,
            seconds=seconds,
            chunk_seconds=chunk_seconds,
            max_parameters=max_parameters,
            max_activation_bytes=max_activation_bytes,
        )
    finally:
        peak = monitor.stop()
    final_sha = _model_sha256(model)
    rss_end = int(process.memory_info().rss)
    rss_delta = max(0, peak - rss_start)
    passed = bool(
        dense["passed"]
        and rss_delta <= max_rss_delta_bytes
        and initial_sha == final_sha
    )
    return {
        "schema_version": "convnext1d_end_to_end_resource_smoke_v1",
        "scope": "train_only_resource_smoke_non_promotable",
        "source_split": "train",
        "promotable": False,
        "candidate_gate_used": False,
        "xgboost_role": "baseline_only_not_model_input_or_gate",
        "tcn_comparison_status": "not_accessed_parallel_boundary",
        "future_dependency_samples": dense["future_dependency_samples"],
        "initial_model_sha256": initial_sha,
        "final_model_sha256": final_sha,
        "parameters_unchanged": initial_sha == final_sha,
        "dense_scan": dense,
        "resource": {
            "rss_measurement": "psutil_sampled_process_rss_5ms_dense_scan",
            "rss_start_bytes": rss_start,
            "rss_end_bytes": rss_end,
            "sampled_peak_rss_bytes": peak,
            "sampled_peak_rss_delta_bytes": rss_delta,
            "max_sampled_peak_rss_delta_bytes": int(max_rss_delta_bytes),
            "parameters": dense["parameters"],
            "parameter_bytes": dense["parameter_bytes"],
            "activation_upper_bound_bytes": dense["activation_upper_bound_bytes"],
            "passed": passed,
        },
        "clinical_metrics_emitted": False,
        "checkpoint_written": False,
        "acceptance_conclusion": (
            "resource_gate_passed_proceed_to_single_fold"
            if passed
            else "controlled_reject"
        ),
        "code_sha256": {
            "runner": _sha256(Path(__file__)),
            "end_to_end_core": _sha256(
                Path(__file__).resolve().parent
                / "optimized_pipeline"
                / "convnext1d_end_to_end.py"
            ),
        },
        "torch_version": torch.__version__,
        "torch_threads": int(torch_threads),
    }


def _stable_record_order(
    records: list[Mapping[str, object]], seed: int, purpose: str
) -> list[Mapping[str, object]]:
    return sorted(
        records,
        key=lambda row: hashlib.sha256(
            (
                f"{seed}:{purpose}:{row['patient_id']}:{row['record_id']}"
            ).encode("utf-8")
        ).digest(),
    )


def run_bounded_signal_smoke(
    store: object,
    outer_plan: object,
    record_reader: Callable[[Mapping[str, object]], tuple[np.ndarray, Mapping[str, object]]],
    *,
    seed: int,
    train_record_limit: int,
    held_record_limit: int,
    max_windows_per_record: int,
    max_record_seconds: int = 600,
    model_config: EndToEndConvNeXtConfig = EndToEndConvNeXtConfig(),
) -> dict[str, object]:
    """Train on bounded train records and densely scan disjoint held records."""

    limits = (
        train_record_limit,
        held_record_limit,
        max_windows_per_record,
        max_record_seconds,
    )
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in limits):
        raise ValueError("signal smoke limits must be positive integers")
    set_deterministic(seed, 1)
    train_patients = set(int(value) for value in outer_plan.train_patient_codes)
    held_patients = set(int(value) for value in outer_plan.held_patient_codes)
    if not train_patients or not held_patients or train_patients & held_patients:
        raise ValueError("signal smoke patient partitions are empty or overlap")
    sample_rows = np.asarray(outer_plan.sample_plan.row_indices, dtype=np.int64)
    sample_weights = np.asarray(outer_plan.sample_plan.sample_weights, dtype=np.float32)
    if sample_rows.ndim != 1 or sample_weights.shape != sample_rows.shape:
        raise ValueError("signal smoke sample plan is misaligned")
    row_weight = {
        int(row): float(weight) for row, weight in zip(sample_rows, sample_weights)
    }
    sampled_record_codes = set(
        int(value) for value in np.asarray(store.record_codes[sample_rows]).tolist()
    )
    train_records = [
        row
        for row in store.records
        if int(row["patient_code"]) in train_patients
        and int(row["record_code"]) in sampled_record_codes
        and int(row["windows"]) <= max_record_seconds
    ]
    held_records = [
        row
        for row in store.records
        if int(row["patient_code"]) in held_patients
        and int(row["outer_fold"]) == int(outer_plan.outer_fold)
        and int(row["windows"]) <= max_record_seconds
    ]
    train_records = _stable_record_order(train_records, seed, "train")[:train_record_limit]
    held_records = _stable_record_order(held_records, seed, "held")[:held_record_limit]
    if len(train_records) != train_record_limit or len(held_records) != held_record_limit:
        raise ValueError("signal smoke cannot satisfy bounded record counts")
    if {
        int(row["patient_code"]) for row in train_records
    } & {int(row["patient_code"]) for row in held_records}:
        raise RuntimeError("outer-held patient entered signal-smoke training")
    model = CausalConvNeXt1DEndToEnd(model_config)
    initial_sha = _model_sha256(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    losses: list[float] = []
    masked_leads = 0
    train_codes: list[int] = []
    train_edf_hashes: list[str] = []
    model.train()
    history = model_config.history_seconds * model_config.sample_rate_hz
    for record in train_records:
        code = int(record["record_code"])
        recording, metadata = record_reader(record)
        lead_mask = np.asarray(metadata.get("lead_mask"), dtype=np.float32)
        expected_samples = int(record["windows"]) * model_config.sample_rate_hz
        if recording.shape != (model_config.channels, expected_samples):
            raise ValueError("signal reader sample coverage disagrees with timeline record")
        if lead_mask.shape != (model_config.channels,) or not np.isin(lead_mask, (0, 1)).all():
            raise ValueError("signal reader lead mask is invalid")
        masked_leads += int(np.count_nonzero(lead_mask == 0))
        edf_sha = str(metadata.get("edf_sha256", "")).lower()
        if len(edf_sha) != 64 or any(value not in "0123456789abcdef" for value in edf_sha):
            raise ValueError("signal reader EDF fingerprint is invalid")
        record_rows = [
            int(row) for row in sample_rows.tolist()
            if int(store.record_codes[int(row)]) == code
        ][:max_windows_per_record]
        if not record_rows:
            raise RuntimeError("selected train record contains no sampled window")
        batch = np.zeros((len(record_rows), model_config.channels, history), dtype=np.float32)
        valid = np.zeros((len(record_rows), history), dtype=np.float32)
        labels = np.empty(len(record_rows), dtype=np.float32)
        weights = np.empty(len(record_rows), dtype=np.float32)
        for index, row in enumerate(record_rows):
            end_float = (float(store.starts[row]) + 1.0) * model_config.sample_rate_hz
            if not np.isfinite(end_float) or end_float != round(end_float):
                raise ValueError("timeline decision cannot map exactly to 50 Hz")
            end = int(round(end_float))
            count = min(history, end)
            batch[index, :, -count:] = recording[:, end - count : end]
            valid[index, -count:] = 1.0
            labels[index] = float(store.labels[row])
            weights[index] = row_weight[row]
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_logits_sequence(
            torch.from_numpy(batch),
            torch.from_numpy(np.repeat(lead_mask[None], len(record_rows), axis=0)),
            torch.from_numpy(valid),
        )[:, -1]
        per_row = F.binary_cross_entropy_with_logits(
            logits, torch.from_numpy(labels), reduction="none"
        )
        loss = torch.sum(per_row * torch.from_numpy(weights)) / torch.sum(
            torch.from_numpy(weights)
        )
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        train_codes.append(code)
        train_edf_hashes.append(edf_sha)
    final_sha = _model_sha256(model)
    if initial_sha == final_sha or not all(np.isfinite(losses)):
        raise RuntimeError("bounded signal smoke did not perform a valid training update")
    held_codes: list[int] = []
    held_edf_hashes: list[str] = []
    held_outputs = 0
    model.eval()
    for record in held_records:
        recording, metadata = record_reader(record)
        lead_mask = np.asarray(metadata.get("lead_mask"), dtype=np.float32)
        expected_samples = int(record["windows"]) * model_config.sample_rate_hz
        if recording.shape != (model_config.channels, expected_samples):
            raise ValueError("held signal sample coverage disagrees with timeline record")
        probabilities = scan_record_dense(
            model,
            recording,
            lead_mask,
            chunk_seconds=model_config.chunk_seconds,
        )
        if probabilities.shape != (int(record["windows"]),):
            raise RuntimeError("held dense scan does not cover every timeline second")
        edf_sha = str(metadata.get("edf_sha256", "")).lower()
        if len(edf_sha) != 64 or any(value not in "0123456789abcdef" for value in edf_sha):
            raise ValueError("held signal EDF fingerprint is invalid")
        masked_leads += int(np.count_nonzero(lead_mask == 0))
        held_outputs += int(probabilities.size)
        held_codes.append(int(record["record_code"]))
        held_edf_hashes.append(edf_sha)
    return {
        "schema_version": "convnext1d_end_to_end_bounded_signal_smoke_v1",
        "source_split": "train",
        "outer_fold": int(outer_plan.outer_fold),
        "candidate_gate_used": False,
        "xgboost_role": "baseline_only_not_model_input_or_gate",
        "initial_model_sha256": initial_sha,
        "final_model_sha256": final_sha,
        "losses": losses,
        "train_record_codes": train_codes,
        "held_record_codes": held_codes,
        "train_record_identity_sha256": hashlib.sha256(
            json.dumps(train_edf_hashes, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "held_record_identity_sha256": hashlib.sha256(
            json.dumps(held_edf_hashes, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "held_decision_outputs": held_outputs,
        "masked_leads": masked_leads,
        "future_dependency_samples": 0,
        "clinical_metrics_emitted": False,
        "checkpoint_written": False,
    }


def run_official_signal_smoke(
    *,
    timeline_store: str | Path,
    fold_manifest: str | Path,
    train_audit: str | Path,
    outer_fold: int,
    seed: int = 42,
    train_record_limit: int = 4,
    held_record_limit: int = 2,
    max_windows_per_record: int = 8,
    max_record_seconds: int = 600,
    max_rss_delta_bytes: int = 512 * 1024 * 1024,
) -> dict[str, object]:
    """Authenticated train-only EDF smoke; deliberately emits no clinical metrics."""

    from Seizure_Detection.prepare_tusz_convnext1d_nested_store import (
        _read_ceribell8_edf_50hz_with_transient_retry,
    )

    set_deterministic(seed, 1)
    process = psutil.Process()
    gc.collect()
    rss_start = int(process.memory_info().rss)
    monitor = _PeakRssMonitor(process)
    monitor.start()
    store = None
    started = time.perf_counter()
    try:
        manifest_path = Path(fold_manifest)
        audit_path = Path(train_audit)
        manifest = _read_json_bound(
            manifest_path, FROZEN_FOLD_MANIFEST_SHA256, "patient fold manifest"
        )
        audit = _read_json_bound(
            audit_path, FROZEN_TRAIN_AUDIT_SHA256, "official train audit"
        )
        if audit.get("split") != "train" or not isinstance(audit.get("records"), list):
            raise ValueError("official audit is not train-only")
        data_root = audit.get("data_root")
        if not isinstance(data_root, str) or not data_root:
            raise ValueError("official train audit data root is invalid")
        outer_assignment = manifest.get("outer_assignment")
        if not isinstance(outer_assignment, dict):
            raise ValueError("patient fold manifest has no outer assignment")
        store = load_train_timeline_store(timeline_store)
        audit_by_identity = {
            (str(row.get("patient_id", "")), str(row.get("record_id", ""))): row
            for row in audit["records"]
            if isinstance(row, dict)
        }
        if len(audit_by_identity) != len(store.records):
            raise ValueError("train audit/timeline record coverage differs")
        for record in store.records:
            identity = (str(record["patient_id"]), str(record["record_id"]))
            audit_row = audit_by_identity.get(identity)
            if (
                outer_assignment.get(identity[0]) != int(record["outer_fold"])
                or audit_row is None
                or audit_row.get("split") != "train"
                or audit_row.get("edf_relative_path") != record["edf_relative_path"]
                or float(audit_row.get("duration_seconds", -1.0))
                != float(record["duration_seconds"])
            ):
                raise ValueError("official train identity/fold binding differs")
        plan = build_single_outer_sample_plan(
            store,
            outer_fold=outer_fold,
            config=TimelineSamplingConfig(seed=seed),
        )

        def authenticated_reader(record: Mapping[str, object]):
            identity = (str(record["patient_id"]), str(record["record_id"]))
            audit_row = audit_by_identity[identity]
            relative = PurePosixPath(str(record["edf_relative_path"]))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("official EDF relative path is unsafe")
            edf_path = Path(data_root).joinpath(*relative.parts)
            return _read_ceribell8_edf_50hz_with_transient_retry(
                edf_path,
                train_audit=audit_path,
                expected_audit_sha256=FROZEN_TRAIN_AUDIT_SHA256,
                allow_missing_leads=True,
                _authenticated_audit_row=audit_row,
                _authenticated_edf_root=data_root,
                _single_pass_integrity=True,
            )

        bounded = run_bounded_signal_smoke(
            store,
            plan,
            authenticated_reader,
            seed=seed,
            train_record_limit=train_record_limit,
            held_record_limit=held_record_limit,
            max_windows_per_record=max_windows_per_record,
            max_record_seconds=max_record_seconds,
        )
    finally:
        if store is not None:
            store.close()
        peak = monitor.stop()
    rss_end = int(process.memory_info().rss)
    rss_delta = max(0, peak - rss_start)
    resource_passed = rss_delta <= max_rss_delta_bytes
    result = {
        **bounded,
        "schema_version": "convnext1d_end_to_end_official_signal_smoke_v1",
        "scope": "official_train_bounded_signal_smoke_non_promotable",
        "promotable": False,
        "fold_manifest_sha256": FROZEN_FOLD_MANIFEST_SHA256,
        "train_audit_sha256": FROZEN_TRAIN_AUDIT_SHA256,
        "timeline_schema_sha256": store.schema_sha256,
        "elapsed_seconds": float(time.perf_counter() - started),
        "resource": {
            "rss_measurement": "psutil_sampled_process_rss_5ms_metadata_edf_train_dense_scan",
            "rss_start_bytes": rss_start,
            "rss_end_bytes": rss_end,
            "sampled_peak_rss_bytes": peak,
            "sampled_peak_rss_delta_bytes": rss_delta,
            "max_sampled_peak_rss_delta_bytes": int(max_rss_delta_bytes),
            "passed": resource_passed,
        },
        "acceptance_conclusion": (
            "signal_smoke_passed_proceed_to_single_fold_nested_oof"
            if resource_passed
            else "controlled_reject"
        ),
        "code_sha256": {
            "runner": _sha256(Path(__file__)),
            "end_to_end_core": _sha256(
                Path(__file__).resolve().parent
                / "optimized_pipeline"
                / "convnext1d_end_to_end.py"
            ),
            "causal_edf_reader": _sha256(
                Path(__file__).resolve().parent
                / "prepare_tusz_convnext1d_nested_store.py"
            ),
        },
    }
    return result


def _read_json_bound(path: Path, expected_sha256: str, label: str) -> dict[str, object]:
    if _sha256(path) != expected_sha256:
        raise ValueError(f"{label} fingerprint mismatch")
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(f"{label} JSON is invalid") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def run_single_fold_preflight(
    *,
    timeline_store: str | Path,
    fold_manifest: str | Path,
    train_audit: str | Path,
    outer_fold: int,
    seed: int = 42,
    max_rss_delta_bytes: int = 512 * 1024 * 1024,
) -> dict[str, object]:
    set_deterministic(seed, 1)
    process = psutil.Process()
    gc.collect()
    rss_start = int(process.memory_info().rss)
    monitor = _PeakRssMonitor(process)
    monitor.start()
    store = None
    try:
        manifest_path = Path(fold_manifest)
        audit_path = Path(train_audit)
        manifest = _read_json_bound(
            manifest_path, FROZEN_FOLD_MANIFEST_SHA256, "patient fold manifest"
        )
        audit = _read_json_bound(
            audit_path, FROZEN_TRAIN_AUDIT_SHA256, "official train audit"
        )
        if audit.get("split") != "train" or not isinstance(audit.get("records"), list):
            raise ValueError("official audit is not train-only")
        outer_assignment = manifest.get("outer_assignment")
        if not isinstance(outer_assignment, dict):
            raise ValueError("patient fold manifest has no outer assignment")
        store = load_train_timeline_store(timeline_store)
        for record in store.records:
            patient_id = str(record["patient_id"])
            if outer_assignment.get(patient_id) != int(record["outer_fold"]):
                raise ValueError("timeline outer assignment disagrees with frozen manifest")
        audit_by_identity = {
            (str(row.get("patient_id", "")), str(row.get("record_id", ""))): row
            for row in audit["records"]
            if isinstance(row, dict)
        }
        if len(audit_by_identity) != len(store.records):
            raise ValueError("train audit/timeline record coverage differs")
        for record in store.records:
            identity = (str(record["patient_id"]), str(record["record_id"]))
            row = audit_by_identity.get(identity)
            if (
                row is None
                or row.get("split") != "train"
                or row.get("edf_relative_path") != record["edf_relative_path"]
                or float(row.get("duration_seconds", -1.0))
                != float(record["duration_seconds"])
            ):
                raise ValueError("train audit/timeline record identity differs")
        plan = build_single_outer_sample_plan(
            store,
            outer_fold=outer_fold,
            config=TimelineSamplingConfig(seed=seed),
        )
        selected_labels = np.asarray(store.labels[plan.sample_plan.row_indices])
        payload = {
            "schema_version": "convnext1d_end_to_end_single_fold_preflight_v1",
            "scope": "formal_train_axis_preflight_no_training",
            "source_split": "train",
            "promotable": False,
            "outer_fold": int(outer_fold),
            "candidate_gate_used": False,
            "xgboost_role": "baseline_only_not_model_input_or_gate",
            "tcn_comparison_status": "not_accessed_parallel_boundary",
            "fold_manifest_sha256": FROZEN_FOLD_MANIFEST_SHA256,
            "train_audit_sha256": FROZEN_TRAIN_AUDIT_SHA256,
            "timeline_schema_sha256": store.schema_sha256,
            "timeline": {
                "rows": store.rows,
                "records": len(store.records),
                "patients": len(set(int(value) for value in np.unique(store.patient_codes))),
                "features_f32_accessed": store.features_accessed,
            },
            "partition": {
                "train_patients": len(plan.train_patient_codes),
                "held_patients": len(plan.held_patient_codes),
                "train_rows": plan.train_rows,
                "held_rows": plan.held_rows,
                "sampled_rows": int(plan.sample_plan.row_indices.size),
                "sampled_positive_rows": int(selected_labels.sum()),
                "sampled_negative_rows": int(selected_labels.size - selected_labels.sum()),
                "sampling_provenance": list(plan.sample_plan.provenance),
            },
            "edf_content_read": False,
            "clinical_metrics_emitted": False,
            "checkpoint_written": False,
            "acceptance_conclusion": "preflight_passed_proceed_to_signal_resource_smoke",
        }
    finally:
        if store is not None:
            store.close()
        peak = monitor.stop()
    rss_end = int(process.memory_info().rss)
    rss_delta = max(0, peak - rss_start)
    resource_passed = rss_delta <= max_rss_delta_bytes
    payload["resource"] = {
        "rss_measurement": "psutil_sampled_process_rss_5ms_metadata_preflight",
        "rss_start_bytes": rss_start,
        "rss_end_bytes": rss_end,
        "sampled_peak_rss_bytes": peak,
        "sampled_peak_rss_delta_bytes": rss_delta,
        "max_sampled_peak_rss_delta_bytes": int(max_rss_delta_bytes),
        "passed": resource_passed,
    }
    if not resource_passed:
        payload["acceptance_conclusion"] = "controlled_reject"
    return payload


def atomic_write_json(path: str | Path, value: object) -> str:
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f"{target.name}.building-{uuid.uuid4().hex}")
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    try:
        with staging.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists():
            raise FileExistsError("concurrent publisher created the output")
        os.rename(staging, target)
    except BaseException:
        try:
            staging.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return hashlib.sha256(payload).hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pure causal ConvNeXt1D full-timeline smoke and preflight"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    synthetic = sub.add_parser("synthetic-smoke")
    synthetic.add_argument("--seed", type=int, default=42)
    synthetic.add_argument("--output-json", type=Path, required=True)
    resource = sub.add_parser("resource-smoke")
    resource.add_argument("--seed", type=int, default=42)
    resource.add_argument("--seconds", type=int, default=300)
    resource.add_argument("--chunk-seconds", type=int, default=10)
    resource.add_argument("--torch-threads", type=int, default=4)
    resource.add_argument("--output-json", type=Path, required=True)
    preflight = sub.add_parser("single-fold-preflight")
    preflight.add_argument("--timeline-store", type=Path, required=True)
    preflight.add_argument("--fold-manifest", type=Path, required=True)
    preflight.add_argument("--train-audit", type=Path, required=True)
    preflight.add_argument("--outer-fold", type=int, choices=range(5), required=True)
    preflight.add_argument("--seed", type=int, default=42)
    preflight.add_argument("--output-json", type=Path, required=True)
    signal = sub.add_parser("signal-smoke")
    signal.add_argument("--timeline-store", type=Path, required=True)
    signal.add_argument("--fold-manifest", type=Path, required=True)
    signal.add_argument("--train-audit", type=Path, required=True)
    signal.add_argument("--outer-fold", type=int, choices=range(5), required=True)
    signal.add_argument("--seed", type=int, default=42)
    signal.add_argument("--train-records", type=int, default=4)
    signal.add_argument("--held-records", type=int, default=2)
    signal.add_argument("--max-windows-per-record", type=int, default=8)
    signal.add_argument("--max-record-seconds", type=int, default=600)
    signal.add_argument("--output-json", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "synthetic-smoke":
        result = run_synthetic_smoke(args.seed)
    elif args.command == "resource-smoke":
        result = run_resource_smoke(
            seed=args.seed,
            seconds=args.seconds,
            chunk_seconds=args.chunk_seconds,
            torch_threads=args.torch_threads,
        )
    elif args.command == "single-fold-preflight":
        result = run_single_fold_preflight(
            timeline_store=args.timeline_store,
            fold_manifest=args.fold_manifest,
            train_audit=args.train_audit,
            outer_fold=args.outer_fold,
            seed=args.seed,
        )
    elif args.command == "signal-smoke":
        result = run_official_signal_smoke(
            timeline_store=args.timeline_store,
            fold_manifest=args.fold_manifest,
            train_audit=args.train_audit,
            outer_fold=args.outer_fold,
            seed=args.seed,
            train_record_limit=args.train_records,
            held_record_limit=args.held_records,
            max_windows_per_record=args.max_windows_per_record,
            max_record_seconds=args.max_record_seconds,
        )
    else:
        raise AssertionError(f"unhandled command: {args.command}")
    digest = atomic_write_json(args.output_json, result)
    print(json.dumps({"status": "published", "sha256": digest, **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
