"""Train-only formal nested OOF runner for TUSZ v16."""

from __future__ import annotations

import argparse
from collections import Counter
import io
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import zipfile

import numpy as np

if __package__ in {None, ""}:
    _repository_root = Path(__file__).resolve().parents[1]
    if str(_repository_root) not in sys.path:
        sys.path.insert(0, str(_repository_root))
    __package__ = "Seizure_Detection"
    from Seizure_Detection.optimized_pipeline.contracts import WindowBatch
    from Seizure_Detection.optimized_pipeline.nested_validation import build_nested_fold_manifest, row_fold_ids
    from Seizure_Detection.optimized_pipeline.nested_oof_v16 import (
        ModelFactories, NestedV16Config, _reference_notifications, fit_candidate_tier_probabilities,
        fit_v11_final_adapter, fit_v11_oof_adapter, make_platt_calibrator, score_v11_adapter,
    )
    from Seizure_Detection.optimized_pipeline.postprocessing import Interval
    from Seizure_Detection.optimized_pipeline.tier_evidence import episode_hard_negative_indices
else:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.nested_validation import build_nested_fold_manifest, row_fold_ids
    from .optimized_pipeline.nested_oof_v16 import (
        ModelFactories, NestedV16Config, _reference_notifications, fit_candidate_tier_probabilities,
        fit_v11_final_adapter, fit_v11_oof_adapter, make_platt_calibrator, score_v11_adapter,
    )
    from .optimized_pipeline.postprocessing import Interval
    from .optimized_pipeline.tier_evidence import episode_hard_negative_indices


_SOURCE_DEPENDENCIES = (
    "optimized_pipeline/__init__.py",
    "optimized_pipeline/features.py",
    "train_tusz_nested_oof_v16.py",
    "benchmark_tusz_nested_oof_v16.py",
    "optimized_pipeline/nested_oof_v16.py",
    "optimized_pipeline/nested_validation.py",
    "optimized_pipeline/continuous_calibration.py",
    "optimized_pipeline/tier_evidence.py",
    "optimized_pipeline/calibration.py",
    "optimized_pipeline/burden.py",
    "optimized_pipeline/contracts.py",
    "optimized_pipeline/enhanced_features.py",
    "optimized_pipeline/modeling.py",
    "optimized_pipeline/postprocessing.py",
    "optimized_pipeline/metrics.py",
    "optimized_pipeline/selection.py",
    "train_tusz_oof_hard_negatives.py",
    "train_tusz_direct_burden_regression.py",
    "train_tusz_tiered_burden_heads.py",
    "train_tusz_tiered_burden_persistence.py",
    "train_tusz_burden_head.py",
    "train_tusz_official_baseline.py",
    "train_tusz_sequential_confirmation.py",
)

_INPUT_NAMES = {"train_data", "train_durations", "train_events_csv"}
_OUTPUT_NAMES = {
    "nested_oof_continuous_predictions.npz", "nested_oof_tier_probabilities.npz",
    "nested_oof_selection.json", "nested_oof_metrics.json", "per_fold_metrics.csv",
    "per_patient_metrics.csv", "continuous_calibration.json",
}
_MODEL_NAMES = {
    "tier10_classifier.ubj", "tier30_classifier.ubj", "tier90_classifier.ubj",
    "direct_burden_regressor.ubj",
}
FORMAL_RANDOM_STATE = 42
FORMAL_OUTPUT_RELATIVE = Path(
    "results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42"
)
RAM_BENCHMARK_OUTPUT_RELATIVE = Path(
    "tmp/tusz_v16_isolated_outer01_benchmark_seed42"
)
_STATUS_BY_ACCEPTED = {
    True: "accepted_on_nested_train_oof",
    False: "rejected_on_nested_train_oof",
}
_AUDIT_MULTIPLICITY = {
    "v11_inner_oof": 4,
    "platt_inner_cross_fitted": 4,
    "v11_outer_final": 1,
    "platt_outer_final": 1,
    "continuous_inner_oof": 4,
    "continuous_outer_final": 1,
    "tier_inner_oof": 8,
    "episode_hard_negative_mining": 1,
    "tier_inner_selection": 2,
    "tier_inner_joint_selection": 1,
    "tier_outer_final": 1,
    "outer_evaluation_duration_provenance": 1,
}
_INNER_AUDIT_COMPONENTS = {
    "v11_inner_oof", "platt_inner_cross_fitted", "continuous_inner_oof",
    "tier_inner_oof",
}
_OUTER_AUDIT_COMPONENTS = {
    "v11_outer_final", "platt_outer_final", "continuous_outer_final",
    "tier_outer_final",
}
_METADATA_AUDIT_COMPONENTS = {
    "outer_evaluation_duration_provenance", "episode_hard_negative_mining",
    "tier_inner_selection", "tier_inner_joint_selection",
}
_FROZEN_IDENTITY_FIELDS = (
    "source_indices", "outer_fold", "patient_ids", "record_ids", "starts_seconds",
)
_MAX_FROZEN_NPZ_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
_MAX_FROZEN_NPZ_MEMBER_BYTES = 256 * 1024 * 1024
_MAX_FROZEN_NPZ_FILE_BYTES = 512 * 1024 * 1024
_MAX_OUTER_FOLD_JSON_BYTES = 64 * 1024 * 1024

_OUTER_FOLD_ARRAY_FIELDS = (
    "outer_source_indices",
    "outer_patient_ids",
    "outer_record_ids",
    "outer_starts_seconds",
    "continuous_prediction",
    "tier10_probability",
    "tier30_probability",
    "tier90_probability",
    "outer_score_count",
)
_OUTER_FOLD_METADATA_FIELDS = (
    "outer_fold",
    "continuous_selection",
    "tier30_selection",
    "selection_source",
    "selection_patients",
    "outer_held_patients",
    "per_patient_metrics",
    "fit_audits",
)


class NullResourceMonitor:
    def __init__(self):
        self.peak_rss_bytes = 0
        self.sample_count = 0
        self.boundaries = []
        self._running = False
        self._lock = threading.Lock()

    def start(self):
        self._running = True
        self.sample("monitor_start")

    def stop(self):
        if self._running:
            self.sample("monitor_stop")
            self._running = False

    def sample(self, boundary):
        with self._lock:
            self.sample_count += 1
            if boundary is not None:
                value = str(boundary)
                if value not in self.boundaries:
                    self.boundaries.append(value)
            return self.peak_rss_bytes


class WorkerInputValidationError(ValueError):
    """A prepare worker failed while validating the frozen train inputs."""

    def __init__(self, message, *, error_type="ValueError"):
        super().__init__(str(message))
        self.error_type = str(error_type)


class _PsutilResourceMonitor(NullResourceMonitor):
    def __init__(self, psutil):
        super().__init__()
        self._process = psutil.Process()
        self._stop_event = threading.Event()
        self._thread = None
        self.error = None

    def sample(self, boundary):
        rss = int(self._process.memory_info().rss)
        with self._lock:
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
            self.sample_count += 1
            if boundary is not None:
                value = str(boundary)
                if value not in self.boundaries:
                    self.boundaries.append(value)
            return self.peak_rss_bytes

    def start(self):
        super().start()
        self._thread = threading.Thread(target=self._poll, name="v16-formal-rss-sampler", daemon=True)
        self._thread.start()

    def _poll(self):
        try:
            while not self._stop_event.wait(0.01):
                self.sample(None)
        except Exception as error:
            with self._lock:
                self.error = error
            self._stop_event.set()

    def stop(self):
        if getattr(self, "_v16_stopped", False):
            return
        self._v16_stop_started = True
        try:
            if self._running:
                self._stop_event.set()
                if self._thread is not None:
                    self._thread.join(timeout=1.0)
                    if self._thread.is_alive():
                        raise RuntimeError("RSS sampler thread did not stop after join timeout")
            super().stop()
            with self._lock:
                error = self.error
            if error is not None:
                raise RuntimeError(f"RSS sampler failed: {error}") from error
        finally:
            self._running = False
            self._v16_stopped = True


def require_resource_monitor():
    try:
        import psutil
    except ImportError as error:
        raise RuntimeError("psutil is required before accepted final training") from error
    return _PsutilResourceMonitor(psutil)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TUSZ v16 train-only nested OOF")
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--train-durations", required=True)
    parser.add_argument("--train-events-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--inference-chunk-rows", type=int, default=25000)
    return parser


def _build_worker_parser(*, prepare: bool) -> argparse.ArgumentParser:
    description = (
        "TUSZ v16 private train-only fold preparation worker"
        if prepare
        else "TUSZ v16 private train-only single outer-fold worker"
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--train-durations", required=True)
    parser.add_argument("--train-events-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--outer-fold-staging", required=True)
    parser.add_argument("--expected-input-token", required=True)
    if not prepare:
        parser.add_argument("--outer-fold", required=True, type=int)
        parser.add_argument("--expected-manifest-token", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--inference-chunk-rows", type=int, default=25000)
    parser.add_argument(
        "--worker-output-kind",
        choices=("formal", "ram_benchmark"),
        default="formal",
        help=argparse.SUPPRESS,
    )
    return parser


def registered_formal_output_directory() -> Path:
    return (Path(__file__).resolve().parent.parent / FORMAL_OUTPUT_RELATIVE).resolve()


def registered_ram_benchmark_output_directory() -> Path:
    return (
        Path(__file__).resolve().parent.parent / RAM_BENCHMARK_OUTPUT_RELATIVE
    ).resolve()


def validate_formal_configuration(random_state, output_directory, registered_directory=None) -> None:
    if type(random_state) is not int or random_state != FORMAL_RANDOM_STATE:
        raise ValueError("random_state must be 42")
    registered = (
        registered_formal_output_directory()
        if registered_directory is None else Path(registered_directory).resolve()
    )
    if Path(output_directory).resolve() != registered:
        raise ValueError(f"output_dir must equal pre-registered formal output: {registered}")


def _formal_command(args) -> list[str]:
    return [
        str(Path(sys.executable).resolve()), "-m",
        "Seizure_Detection.train_tusz_nested_oof_v16",
        "--train-data", str(Path(args.train_data).resolve()),
        "--train-durations", str(Path(args.train_durations).resolve()),
        "--train-events-csv", str(Path(args.train_events_csv).resolve()),
        "--output-dir", str(Path(args.output_dir).resolve()),
        "--random-state", str(int(args.random_state)),
        "--n-estimators", str(int(args.n_estimators)),
        "--max-depth", str(int(args.max_depth)),
        "--inference-chunk-rows", str(int(args.inference_chunk_rows)),
    ]


def validate_output_directory(path: str | Path) -> Path:
    output = Path(path).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    return output


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("JSON values must be finite")
    return value


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(_json_value(value), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )


def _atomic_write_json(path: Path, value) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    _write_json(temporary, value)
    temporary.replace(path)


def stream_fingerprint(path: str | Path, chunk_bytes: int = 4 * 1024 * 1024) -> dict:
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes < 1:
        raise ValueError("chunk_bytes must be a positive integer")
    resolved = Path(path).resolve()
    before = resolved.stat()
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    after = resolved.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"file changed while hashing: {resolved}")
    return {"path": str(resolved), "size_bytes": after.st_size, "sha256": digest.hexdigest()}


def freeze_token(protocol: dict) -> str:
    payload = {key: value for key, value in protocol.items() if key != "freeze_token"}
    encoded = json.dumps(_json_value(payload), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validated_source_summary(value) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"count", "sha256"}
        and type(value["count"]) is int
        and value["count"] > 0
        and isinstance(value["sha256"], str)
        and bool(value["sha256"])
    )


def _registry_source_indices(registry, patients):
    mask = np.isin(registry["patient_ids"], sorted(patients))
    return registry["source_indices"][mask], set(registry["record_ids"][mask].tolist())


def _validate_episode_source_provenance(audit, outer_training, registry) -> bool:
    training = audit.get("training_patients")
    records = audit.get("training_records")
    provenance = audit.get("source_provenance")
    selected = audit.get("selected_source_indices")
    if (
        not _unique_nonempty_string_list(training)
        or set(training) != set(outer_training)
        or not _unique_nonempty_string_list(records)
        or not isinstance(provenance, dict)
        or set(provenance) != {"training"}
        or not _validated_source_summary(provenance["training"])
        or not isinstance(selected, list)
        or not selected
    ):
        return False
    values = np.asarray(selected)
    if (
        values.ndim != 1
        or values.dtype.kind not in "iu"
        or len(set(values.tolist())) != values.size
    ):
        return False
    positions = {
        int(value): index for index, value in enumerate(registry["source_indices"])
    }
    if any(int(value) not in positions for value in values):
        return False
    resolved = np.asarray([positions[int(value)] for value in values], dtype=np.int64)
    selected_patients = registry["patient_ids"][resolved].astype(str)
    selected_records = registry["record_ids"][resolved].astype(str)
    if (
        not set(selected_patients.tolist()).issubset(set(training))
        or set(selected_records.tolist()) != set(records)
        or provenance["training"] != _source_identity_summary(values.tolist())
        or any(int(np.sum(selected_patients == patient)) > 1500 for patient in set(training))
    ):
        return False
    return True


def _validate_fit_audit_schema(row, held, held_records, outer_training, registry) -> bool:
    audits = row["fit_audits"]
    components = [audit.get("component") for audit in audits if isinstance(audit, dict)]
    if {name: components.count(name) for name in _AUDIT_MULTIPLICITY} != _AUDIT_MULTIPLICITY:
        return False
    if len(components) != sum(_AUDIT_MULTIPLICITY.values()):
        return False
    inner_components = {
        "v11_inner_oof", "platt_inner_cross_fitted", "continuous_inner_oof"
    }
    for component in inner_components:
        if {audit.get("fold") for audit in audits if audit.get("component") == component} != set(range(4)):
            return False
    tier_inner = [audit for audit in audits if audit.get("component") == "tier_inner_oof"]
    if {
        (audit.get("sampler_candidate"), audit.get("fold")) for audit in tier_inner
    } != {
        (sampler, fold)
        for sampler in ("baseline_sampler", "episode_hard_negative_sampler")
        for fold in range(4)
    }:
        return False
    selections = [audit for audit in audits if audit.get("component") == "tier_inner_selection"]
    if {audit.get("sampler_candidate") for audit in selections} != {
        "baseline_sampler", "episode_hard_negative_sampler"
    }:
        return False
    if any(
        audit.get("evaluated_tier30_grid_count") != 27
        or audit.get("candidate_count") != 27
        or audit.get("bootstrap_count") != 27
        for audit in selections
    ):
        return False
    joint = next(audit for audit in audits if audit.get("component") == "tier_inner_joint_selection")
    if joint.get("candidate_count") != 54:
        return False
    selected = joint.get("selection_patients")
    if not _unique_nonempty_string_list(selected) or set(selected) != outer_training:
        return False
    patient_components = _INNER_AUDIT_COMPONENTS | _OUTER_AUDIT_COMPONENTS
    for audit in audits:
        component = audit["component"]
        if component in patient_components:
            training = audit.get("training_patients")
            scored = audit.get("scored_patients")
            training_records = audit.get("training_records")
            scored_records = audit.get("scored_records")
            provenance = audit.get("source_provenance")
            if (
                not _unique_nonempty_string_list(training)
                or not _unique_nonempty_string_list(scored)
                or not _unique_nonempty_string_list(training_records)
                or not _unique_nonempty_string_list(scored_records)
                or set(training_records) & set(scored_records)
                or not isinstance(provenance, dict)
                or set(provenance) != {"training", "scored"}
                or not all(_validated_source_summary(value) for value in provenance.values())
            ):
                return False
            training_set, scored_set = set(training), set(scored)
            if training_set & held or not training_set.issubset(outer_training):
                return False
            for role, patients, records in (
                ("training", training_set, set(training_records)),
                ("scored", scored_set, set(scored_records)),
            ):
                expected_indices, expected_records = _registry_source_indices(registry, patients)
                if (
                    records != expected_records
                    or provenance[role] != _source_identity_summary(expected_indices.tolist())
                ):
                    return False
            if component in _OUTER_AUDIT_COMPONENTS:
                if training_set != outer_training or scored_set != held or set(scored_records) != held_records:
                    return False
            elif training_set & scored_set or training_set | scored_set != outer_training:
                return False
        elif component == "episode_hard_negative_mining":
            if not _validate_episode_source_provenance(
                audit, outer_training, registry
            ):
                return False
        elif component == "outer_evaluation_duration_provenance":
            records = audit.get("records")
            patients = audit.get("patients")
            if not isinstance(records, list) or not records or not isinstance(patients, list) or not patients:
                return False
            record_ids = [item.get("record_id") for item in records if isinstance(item, dict)]
            patient_ids = [item.get("patient_id") for item in patients if isinstance(item, dict)]
            if (
                not _unique_nonempty_string_list(record_ids)
                or set(record_ids) != held_records
                or not _unique_nonempty_string_list(patient_ids)
                or set(patient_ids) != held
                or not isinstance(audit.get("fold_totals"), dict)
            ):
                return False
    return True


def _load_frozen_oof_npz(expected, prediction_fields):
    path = Path(expected["path"]).resolve()
    required = set(_FROZEN_IDENTITY_FIELDS) | set(prediction_fields)
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        if (
            before.st_size != expected["size_bytes"]
            or before.st_size < 0
            or before.st_size > _MAX_FROZEN_NPZ_FILE_BYTES
        ):
            raise ValueError("frozen OOF artifact has an invalid bounded snapshot size")
        snapshot = source.read(_MAX_FROZEN_NPZ_FILE_BYTES + 1)
        after = os.fstat(source.fileno())
        if (
            len(snapshot) != before.st_size
            or len(snapshot) > _MAX_FROZEN_NPZ_FILE_BYTES
            or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        ):
            raise ValueError("frozen OOF artifact changed during bounded snapshot read")
    if hashlib.sha256(snapshot).hexdigest() != expected["sha256"]:
        raise ValueError("frozen OOF snapshot does not match its protocol fingerprint")
    with zipfile.ZipFile(io.BytesIO(snapshot), "r") as archive:
        members = archive.infolist()
        names = [member.filename for member in members]
        if (
            len(names) != len(set(names))
            or set(names) != {f"{name}.npy" for name in required}
            or any(member.is_dir() or member.flag_bits & 0x1 for member in members)
            or any(member.file_size > _MAX_FROZEN_NPZ_MEMBER_BYTES for member in members)
            or sum(member.file_size for member in members) > _MAX_FROZEN_NPZ_UNCOMPRESSED_BYTES
        ):
            raise ValueError("frozen OOF NPZ archive is unsafe or has an unexpected schema")
        for member in members:
            with archive.open(member, "r") as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version in {(2, 0), (3, 0)}:
                    shape, _fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("frozen OOF NPZ member uses an unsupported NPY version")
                if dtype.hasobject or len(shape) != 1:
                    raise ValueError("frozen OOF NPZ member has unsafe dtype or shape")
                expected_bytes = int(np.prod(shape, dtype=np.int64)) * int(dtype.itemsize)
                if expected_bytes < 0 or expected_bytes > member.file_size:
                    raise ValueError("frozen OOF NPZ member payload is inconsistent")
    with np.load(io.BytesIO(snapshot), allow_pickle=False) as frozen:
        arrays = {name: np.asarray(frozen[name]) for name in required}
    if stream_fingerprint(path) != expected:
        raise ValueError("frozen OOF path changed after immutable snapshot load")
    rows = arrays["source_indices"].size
    if (
        rows == 0
        or any(arrays[name].shape != (rows,) for name in required)
        or arrays["source_indices"].dtype != np.dtype(np.int64)
        or arrays["outer_fold"].dtype != np.dtype(np.int64)
        or arrays["patient_ids"].dtype.kind != "U"
        or arrays["record_ids"].dtype.kind != "U"
        or arrays["starts_seconds"].dtype != np.dtype(np.float64)
        or any(arrays[name].dtype.kind not in "fiu" for name in prediction_fields)
        or any(not np.isfinite(arrays[name]).all() for name in ("starts_seconds", *prediction_fields))
    ):
        raise ValueError("frozen OOF arrays have invalid shape or dtype")
    sources = arrays["source_indices"]
    folds = arrays["outer_fold"]
    patients = arrays["patient_ids"].astype(str)
    records = arrays["record_ids"].astype(str)
    starts = arrays["starts_seconds"]
    if (
        len(set(sources.tolist())) != rows
        or set(folds.tolist()) != set(range(5))
        or any(not value for value in patients)
        or any(not value for value in records)
        or len(set(zip(patients.tolist(), records.tolist(), starts.tolist()))) != rows
    ):
        raise ValueError("frozen OOF row identity registry is invalid")
    patient_folds, record_owners, last_starts = {}, {}, {}
    for fold, patient, record, start in zip(folds, patients, records, starts):
        if patient_folds.setdefault(patient, int(fold)) != int(fold):
            raise ValueError("frozen OOF patient spans outer folds")
        if record_owners.setdefault(record, (patient, int(fold))) != (patient, int(fold)):
            raise ValueError("frozen OOF record ownership is inconsistent")
        if record in last_starts and float(start) <= last_starts[record]:
            raise ValueError("frozen OOF record starts are not strictly increasing")
        last_starts[record] = float(start)
    return {name: arrays[name] for name in _FROZEN_IDENTITY_FIELDS}


def _frozen_oof_identity_registry(groups):
    continuous = _load_frozen_oof_npz(
        groups["outputs"]["nested_oof_continuous_predictions.npz"],
        ("continuous_prediction",),
    )
    tier = _load_frozen_oof_npz(
        groups["outputs"]["nested_oof_tier_probabilities.npz"],
        ("tier10_probability", "tier30_probability", "tier90_probability"),
    )
    if any(not np.array_equal(continuous[name], tier[name]) for name in _FROZEN_IDENTITY_FIELDS):
        raise ValueError("frozen OOF identity registries disagree")
    return continuous


def _valid_embedded_fingerprint(value, expected_path: Path) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"path", "size_bytes", "sha256"}
        and isinstance(value["path"], str)
        and Path(value["path"]).resolve() == Path(expected_path).resolve()
        and type(value["size_bytes"]) is int
        and value["size_bytes"] > 0
        and _valid_sha256_token(value["sha256"])
    )


def _validate_isolated_worker_execution(protocol, groups) -> bool:
    execution = protocol.get("isolated_worker_execution")
    if (
        not isinstance(execution, dict)
        or set(execution) != {"format_version", "mode", "prepare", "folds"}
        or execution["format_version"] != 1
        or execution["mode"] != "sequential_process_isolation"
    ):
        return False
    formal_root = Path(protocol["formal_output_directory"]).resolve()
    staging = (formal_root / ".outer-fold-staging").resolve()
    input_token = freeze_token({"inputs": groups["inputs"]})
    manifest_path = Path(
        groups["fold_manifest"]["patient_fold_manifest.json"]["path"]
    ).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_token = _manifest_token(manifest)
    prepare = execution["prepare"]
    if (
        not isinstance(prepare, dict)
        or set(prepare)
        != {"format_version", "input_token", "manifest_token", "resource", "payload"}
        or prepare["format_version"] != 1
        or prepare["input_token"] != input_token
        or prepare["manifest_token"] != manifest_token
        or not isinstance(prepare["resource"], dict)
        or set(prepare["resource"]) != {"peak_rss_bytes", "sample_count"}
        or any(
            type(prepare["resource"][name]) is not int
            or prepare["resource"][name] < 0
            for name in ("peak_rss_bytes", "sample_count")
        )
        or not _valid_embedded_fingerprint(
            prepare["payload"], staging / "prepare.json"
        )
    ):
        return False
    worker_peaks = [prepare["resource"]["peak_rss_bytes"]]
    folds = execution["folds"]
    if not isinstance(folds, list) or len(folds) != 5:
        return False
    observed = set()
    for row in folds:
        if (
            not isinstance(row, dict)
            or set(row)
            != {"format_version", "outer_fold", "identity", "resource", "payloads"}
            or row["format_version"] != 1
            or type(row["outer_fold"]) is not int
            or row["outer_fold"] not in range(5)
            or row["outer_fold"] in observed
            or row["identity"]
            != {"input_token": input_token, "manifest_token": manifest_token}
            or not isinstance(row["resource"], dict)
            or set(row["resource"]) != {"peak_rss_bytes", "sample_count"}
            or any(
                type(row["resource"][name]) is not int
                or row["resource"][name] < 0
                for name in ("peak_rss_bytes", "sample_count")
            )
            or not isinstance(row["payloads"], dict)
            or set(row["payloads"]) != {"npz", "json"}
        ):
            return False
        fold = row["outer_fold"]
        observed.add(fold)
        worker_peaks.append(row["resource"]["peak_rss_bytes"])
        if not _valid_embedded_fingerprint(
            row["payloads"]["npz"], staging / f"fold_{fold}.npz"
        ) or not _valid_embedded_fingerprint(
            row["payloads"]["json"], staging / f"fold_{fold}.json"
        ):
            return False
    return (
        observed == set(range(5))
        and protocol["peak_rss_bytes"] >= max(worker_peaks)
    )


def verify_frozen_protocol(protocol: dict) -> bool:
    try:
        if not isinstance(protocol, dict) or protocol.get("format_version") != 1:
            return False
        if not isinstance(protocol.get("freeze_token"), str) or freeze_token(protocol) != protocol["freeze_token"]:
            return False
        if protocol.get("access_audit") != {
            "dev_loaded": False,
            "eval_loaded": False,
            "historical_metrics_loaded": False,
        }:
            return False
        accepted = protocol.get("accepted")
        if type(accepted) is not bool or protocol.get("status") != _STATUS_BY_ACCEPTED[accepted]:
            return False
        checks = protocol.get("checks")
        if not isinstance(checks, dict) or not checks or "all" not in checks:
            return False
        component_checks = [value for key, value in checks.items() if key != "all"]
        if not component_checks or any(type(value) is not bool for value in checks.values()):
            return False
        if accepted:
            if checks["all"] is not True or not all(value is True for value in component_checks):
                return False
        elif checks["all"] is True or not any(value is False for value in component_checks):
            return False
        if protocol.get("random_state") != FORMAL_RANDOM_STATE:
            return False
        formal_output = protocol.get("formal_output_directory")
        if not isinstance(formal_output, str):
            return False
        command = protocol.get("command")
        if not isinstance(command, list) or command != _command_from_protocol(protocol):
            return False
        runtime = protocol.get("runtime_seconds")
        peak = protocol.get("peak_rss_bytes")
        if isinstance(runtime, bool) or not isinstance(runtime, (int, float)) or not np.isfinite(runtime) or runtime < 0.0:
            return False
        if isinstance(peak, bool) or not isinstance(peak, int) or peak < 0:
            return False
        if protocol.get("candidate_protocol") != _candidate_protocol():
            return False
        fold_audits = protocol.get("fit_isolation_audits")
        if not isinstance(fold_audits, list) or len(fold_audits) != 5:
            return False
        groups = protocol.get("groups")
        if not isinstance(groups, dict) or not isinstance(groups.get("outputs"), dict):
            return False
        registry = _frozen_oof_identity_registry(groups)
        if not _validate_isolated_worker_execution(protocol, groups):
            return False
        if {row.get("outer_fold") for row in fold_audits if isinstance(row, dict)} != set(range(5)):
            return False
        observed_held = set()
        for row in fold_audits:
            if row.get("isolation_pass") is not True or not isinstance(row.get("fit_audits"), list) or not row["fit_audits"]:
                return False
            held_value = row.get("held_patients")
            if not _unique_nonempty_string_list(held_value):
                return False
            held = set(held_value)
            if held & observed_held:
                return False
            observed_held.update(held)
        all_held = set(observed_held)
        for row in fold_audits:
            held = set(row["held_patients"])
            outer_training = all_held - held
            held_records_value = row.get("held_records")
            if not _unique_nonempty_string_list(held_records_value):
                return False
            fold = int(row["outer_fold"])
            mask = registry["outer_fold"] == fold
            if (
                set(registry["patient_ids"][mask].tolist()) != held
                or set(registry["record_ids"][mask].tolist()) != set(held_records_value)
                or not _validate_fit_audit_schema(
                    row, held, set(held_records_value), outer_training, registry
                )
            ):
                return False
        required = {"source", "inputs", "fold_manifest", "environment", "outputs", "models"}
        if not isinstance(groups, dict) or set(groups) != required:
            return False
        if set(groups["source"]) != set(_SOURCE_DEPENDENCIES):
            return False
        expected_names = {
            "inputs": _INPUT_NAMES,
            "fold_manifest": {"patient_fold_manifest.json"},
            "environment": {"environment_versions.json"},
            "outputs": _OUTPUT_NAMES,
            "models": _MODEL_NAMES if protocol.get("accepted") is True else set(),
        }
        for group, names in expected_names.items():
            if set(groups[group]) != names:
                return False
        canonical = protocol.get("artifact_paths")
        if not isinstance(canonical, dict) or set(canonical) != required:
            return False
        source_root = Path(__file__).resolve().parent
        formal_root = Path(formal_output).resolve()
        for name in _SOURCE_DEPENDENCIES:
            if Path(groups["source"][name]["path"]).resolve() != (source_root / name).resolve():
                return False
        for group in sorted(required):
            items = groups[group]
            if not isinstance(items, dict) or (not items and (group != "models" or protocol.get("accepted") is True)):
                return False
            expected_paths = {
                name: str(Path(item["path"]).resolve())
                for name, item in items.items()
                if isinstance(item, dict) and isinstance(item.get("path"), str)
            }
            if canonical.get(group) != expected_paths:
                return False
            for name, expected in items.items():
                if not isinstance(name, str) or not isinstance(expected, dict):
                    return False
                if set(expected) != {"path", "size_bytes", "sha256"}:
                    return False
                resolved = Path(expected["path"]).resolve()
                if group not in {"inputs", "source"} and resolved.name != name:
                    return False
                if group in {"fold_manifest", "environment", "outputs", "models"} and resolved.parent != formal_root:
                    return False
                observed = stream_fingerprint(expected["path"])
                if observed != expected:
                    return False
        return True
    except (OSError, TypeError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def _command_from_protocol(protocol: dict) -> list[str]:
    groups = protocol.get("groups", {})
    inputs = groups.get("inputs", {})
    try:
        return [
            str(Path(sys.executable).resolve()), "-m",
            "Seizure_Detection.train_tusz_nested_oof_v16",
            "--train-data", str(Path(inputs["train_data"]["path"]).resolve()),
            "--train-durations", str(Path(inputs["train_durations"]["path"]).resolve()),
            "--train-events-csv", str(Path(inputs["train_events_csv"]["path"]).resolve()),
            "--output-dir", str(Path(protocol["formal_output_directory"]).resolve()),
            "--random-state", "42",
            "--n-estimators", str(int(protocol["model_parameters"]["n_estimators"])),
            "--max-depth", str(int(protocol["model_parameters"]["max_depth"])),
            "--inference-chunk-rows", str(int(protocol["model_parameters"]["inference_chunk_rows"])),
        ]
    except (KeyError, TypeError, ValueError):
        return []


def source_dependency_paths() -> tuple[Path, ...]:
    root = Path(__file__).resolve().parent
    paths = tuple((root / relative).resolve() for relative in _SOURCE_DEPENDENCIES)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"source dependency is unavailable: {missing}")
    return paths


def _nonempty_string_list(value) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and bool(item) for item in value)


def _unique_nonempty_string_list(value) -> bool:
    return _nonempty_string_list(value) and len(set(value)) == len(value)


def _environment_versions() -> dict:
    packages = {
        "numpy": "numpy",
        "scipy": "scipy",
        "scikit_learn": "scikit-learn",
        "xgboost": "xgboost",
        "psutil": "psutil",
    }
    versions = {"python": platform.python_version(), "python_executable": str(Path(sys.executable).resolve())}
    for name, distribution in packages.items():
        try:
            versions[name] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _fingerprint_group(paths: dict[str, str | Path]) -> dict[str, dict]:
    return {name: stream_fingerprint(path) for name, path in sorted(paths.items())}


class ProtocolDriftError(RuntimeError):
    pass


class ModelPublicationError(RuntimeError):
    pass


def _available_fingerprints(paths: dict[str, str | Path]) -> tuple[dict, dict]:
    fingerprints, errors = {}, {}
    for name, path in sorted(paths.items()):
        try:
            fingerprints[name] = stream_fingerprint(path)
        except (OSError, TypeError, ValueError) as error:
            errors[name] = f"{type(error).__name__}: {error}"
    return fingerprints, errors


def _approved_baseline(input_paths: dict[str, str | Path]) -> dict[str, dict]:
    source_paths = {str(path): path for path in source_dependency_paths()}
    return {
        "inputs": _fingerprint_group(input_paths),
        "source": _fingerprint_group(source_paths),
    }


def _assert_approved_unchanged(baseline: dict[str, dict], input_paths, stage: str) -> None:
    try:
        current = {
            "inputs": _fingerprint_group(input_paths),
            "source": _fingerprint_group({str(path): path for path in source_dependency_paths()}),
        }
    except (OSError, TypeError, ValueError) as error:
        text = str(error)
        group = "inputs" if any(str(Path(path).resolve()) in text for path in input_paths.values()) else "source"
        raise ProtocolDriftError(f"{group} fingerprint failed during {stage}: {type(error).__name__}: {error}") from error
    changed = [name for name in ("inputs", "source") if current[name] != baseline[name]]
    if changed:
        raise ProtocolDriftError(f"{', '.join(changed)} changed during {stage}")


def _candidate_protocol() -> dict:
    states = [
        {"threshold": threshold, "window_seconds": window, "ratio": ratio,
         "k_seconds": int(np.ceil(window * ratio))}
        for threshold in (0.80, 0.82, 0.84)
        for window in (60, 75, 90)
        for ratio in (0.8, 0.9, 1.0)
    ]
    samplers = ["baseline_sampler", "episode_hard_negative_sampler"]
    return {
        "continuous_candidates": ["identity", "intercept_only"],
        "tier30_sampler_candidates": samplers,
        "tier30_state_candidates": states,
        "tier30_joint_candidate_table": [
            {"model_candidate": sampler, **state}
            for sampler in samplers for state in states
        ],
        "ranking_rule": [
            "point_estimate_gates", "bootstrap_sensitivity_p10_desc",
            "bootstrap_false_p90_asc", "pooled_sensitivity_desc",
            "pooled_false_per_hour_asc", "simpler_state", "baseline_sampler",
        ],
        "stopping_rule": "single preregistered pass; no adaptive second search",
        "maximum_candidates": {"continuous": 2, "tier30_joint": 54, "tier30_states_per_sampler": 27},
    }


def _source_identity_summary(indices) -> dict:
    values = sorted(int(value) for value in indices)
    if not values or len(values) != len(set(values)):
        raise ValueError("audit source indices must be non-empty and unique")
    payload = ",".join(str(value) for value in values).encode("ascii")
    return {"count": len(values), "sha256": hashlib.sha256(payload).hexdigest()}


def _compact_audit(audit, patient_ids, record_ids, source_indices) -> dict:
    component = audit.get("component")
    compact = {"component": component}
    for name in (
        "fold", "sampler_candidate", "evaluated_tier30_grid_count",
        "candidate_count", "bootstrap_count", "selection_patients",
        "records", "patients", "fold_totals", "selected_source_indices",
    ):
        if name in audit:
            compact[name] = _json_value(audit[name])
    if component in _INNER_AUDIT_COMPONENTS | _OUTER_AUDIT_COMPONENTS:
        training = [str(value) for value in audit.get("training_patients", [])]
        scored = [str(value) for value in audit.get("scored_patients", [])]
        if not _unique_nonempty_string_list(training) or not _unique_nonempty_string_list(scored):
            raise ValueError(f"{component} patient provenance is incomplete")
        compact["training_patients"] = training
        compact["scored_patients"] = scored
        provenance = {}
        for role, patients, field in (
            ("training", set(training), "fit_source_indices"),
            ("scored", set(scored), "scored_source_indices"),
        ):
            raw = audit.get(field)
            if not isinstance(raw, list) or not raw:
                raise ValueError(f"{component} {role} source provenance is incomplete")
            values = np.asarray(raw, dtype=np.int64)
            positions = {int(value): index for index, value in enumerate(source_indices)}
            if any(int(value) not in positions for value in values):
                raise ValueError(f"{component} {role} source provenance is outside OOF registry")
            resolved = np.asarray([positions[int(value)] for value in values], dtype=np.int64)
            if set(patient_ids[resolved].astype(str)) != patients:
                raise ValueError(f"{component} {role} source provenance does not match patients")
            compact[f"{role}_records"] = sorted(set(record_ids[resolved].astype(str)))
            provenance[role] = _source_identity_summary(values.tolist())
        compact["source_provenance"] = provenance
    elif component == "episode_hard_negative_mining":
        training = [str(value) for value in audit.get("training_patients", [])]
        raw = audit.get("selected_source_indices")
        if not _unique_nonempty_string_list(training) or not isinstance(raw, list) or not raw:
            raise ValueError("episode mining provenance is incomplete")
        positions = {int(value): index for index, value in enumerate(source_indices)}
        values = np.asarray(raw, dtype=np.int64)
        if any(int(value) not in positions for value in values):
            raise ValueError("episode mining source provenance is outside OOF registry")
        resolved = np.asarray([positions[int(value)] for value in values], dtype=np.int64)
        if not set(patient_ids[resolved].astype(str)).issubset(set(training)):
            raise ValueError("episode mining source provenance does not match patients")
        compact["training_patients"] = training
        compact["training_records"] = sorted(set(record_ids[resolved].astype(str)))
        compact["source_provenance"] = {"training": _source_identity_summary(values.tolist())}
    return compact


def _per_fold_fit_isolation_audits(combined: dict) -> list[dict]:
    fit_audits = combined.get("fit_audits", {})
    folds = {int(row["outer_fold"]): row for row in combined.get("folds", []) if "outer_fold" in row}
    held_by_fold = combined.get("outer_held_patients")
    patient_ids = np.asarray(combined.get("patient_ids", [])).astype(str)
    record_ids = np.asarray(combined.get("record_ids", [])).astype(str)
    source_indices = np.asarray(combined.get("source_indices", []), dtype=np.int64)
    outer_fold = np.asarray(combined.get("outer_fold", []))
    if not (patient_ids.ndim == record_ids.ndim == source_indices.ndim == outer_fold.ndim == 1) or not (
        patient_ids.size == record_ids.size == source_indices.size == outer_fold.size
    ) or patient_ids.size == 0 or len(set(source_indices.tolist())) != source_indices.size:
        raise ValueError("combined OOF identity registry is incomplete")
    if outer_fold.dtype.kind not in "iu" or set(outer_fold.tolist()) != set(range(5)):
        raise ValueError("combined OOF outer-fold registry is incomplete")
    derived_held = {
        fold: sorted(set(patient_ids[outer_fold == fold].tolist())) for fold in range(5)
    }
    if any(not patients for patients in derived_held.values()):
        raise ValueError("combined OOF held patient registry is incomplete")
    patient_folds = {}
    for fold, patient in zip(outer_fold, patient_ids):
        if patient_folds.setdefault(str(patient), int(fold)) != int(fold):
            raise ValueError("combined OOF patient spans held folds")
    if held_by_fold is not None:
        if not isinstance(held_by_fold, dict):
            raise ValueError("optional held patient registry is invalid")
        observed = {}
        for key, values in held_by_fold.items():
            if isinstance(key, bool) or not isinstance(key, (int, str)):
                raise ValueError("optional held patient registry keys are invalid")
            try:
                normalized = int(key)
            except ValueError as error:
                raise ValueError("optional held patient registry keys are invalid") from error
            if str(normalized) != str(key) or normalized in observed:
                raise ValueError("optional held patient registry keys are duplicate or noncanonical")
            observed[normalized] = sorted(str(value) for value in values)
        if set(observed) != set(range(5)):
            raise ValueError("optional held patient registry keys must be exactly folds 0..4")
        if observed != derived_held:
            raise ValueError("optional held patient registry disagrees with OOF identities")
    all_patients = set(patient_ids.tolist())
    if isinstance(fit_audits, list):
        return [{"outer_fold": None, "isolation_pass": combined.get("isolation_pass"), "held_patients": [], "fit_audits": fit_audits}]
    rows = []
    for fold, audits in sorted(fit_audits.items(), key=lambda item: int(item[0])):
        held = derived_held[int(fold)]
        training = sorted(all_patients - set(held))
        compact_flags = [
            isinstance(audit, dict) and "source_provenance" in audit
            for audit in audits
            if isinstance(audit, dict)
            and audit.get("component")
            in (_INNER_AUDIT_COMPONENTS | _OUTER_AUDIT_COMPONENTS | {"episode_hard_negative_mining"})
        ]
        if compact_flags and any(compact_flags) and not all(compact_flags):
            raise ValueError("combined OOF audit schema mixes raw and compact provenance")
        normalized = (
            [_json_value(dict(audit)) for audit in audits]
            if compact_flags and all(compact_flags)
            else [
                _compact_audit(dict(audit), patient_ids, record_ids, source_indices)
                for audit in audits
            ]
        )
        held_records = sorted(set(record_ids[outer_fold == int(fold)]))
        row = {
            "outer_fold": int(fold),
            "isolation_pass": folds.get(int(fold), {}).get("isolation_pass", combined.get("isolation_pass")),
            "held_patients": held,
            "held_records": held_records,
            "fit_audits": normalized,
        }
        registry = {
            "source_indices": source_indices,
            "patient_ids": patient_ids,
            "record_ids": record_ids,
        }
        if not _validate_fit_audit_schema(
            row, set(held), set(held_records), set(training), registry
        ):
            raise ValueError("combined OOF compact audit verification failed")
        rows.append(row)
    return rows


def compact_outer_fold_result(result, batch: WindowBatch, manifest: dict) -> dict:
    """Validate one fold locally and remove unbounded row lists before transport."""
    if not isinstance(batch, WindowBatch) or batch.size < 1:
        raise ValueError("outer-fold transport batch is invalid")
    fold = int(getattr(result, "outer_fold", -1))
    folds = manifest.get("outer_folds") if isinstance(manifest, dict) else None
    if not isinstance(folds, list) or fold < 0 or fold >= len(folds):
        raise ValueError("outer-fold transport manifest is invalid")
    entry = next(
        (row for row in folds if isinstance(row, dict) and row.get("fold") == fold),
        None,
    )
    if entry is None:
        raise ValueError("outer-fold transport manifest entry is missing")
    source_indices = np.asarray(result.outer_source_indices)
    if (
        source_indices.ndim != 1
        or source_indices.size == 0
        or source_indices.dtype.kind not in "iu"
        or len(set(source_indices.tolist())) != source_indices.size
        or np.any(source_indices < 0)
        or np.any(source_indices >= batch.size)
    ):
        raise ValueError("outer-fold transport source indices are invalid")
    source_indices = source_indices.astype(np.int64, copy=False)
    expected_held = set(entry.get("held_out_patients", []))
    actual_held = set(batch.patient_ids[source_indices].astype(str))
    if not expected_held or actual_held != expected_held:
        raise ValueError("outer-fold transport held patients do not match manifest")
    arrays = {
        "outer_source_indices": source_indices,
        "outer_patient_ids": np.asarray(result.outer_patient_ids).astype(str),
        "outer_record_ids": np.asarray(result.outer_record_ids).astype(str),
        "outer_starts_seconds": np.asarray(result.outer_starts_seconds, dtype=np.float64),
        "continuous_prediction": np.asarray(result.continuous_prediction, dtype=np.float32),
        "tier10_probability": np.asarray(result.tier10_probability, dtype=np.float32),
        "tier30_probability": np.asarray(result.tier30_probability, dtype=np.float32),
        "tier90_probability": np.asarray(result.tier90_probability, dtype=np.float32),
        "outer_score_count": np.asarray(result.outer_score_count, dtype=np.int8),
    }
    if any(value.shape != source_indices.shape for value in arrays.values()):
        raise ValueError("outer-fold transport arrays are not aligned")
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("outer-fold transport arrays must not contain objects")
    if any(
        not np.isfinite(arrays[name]).all()
        for name in (
            "outer_starts_seconds",
            "continuous_prediction",
            "tier10_probability",
            "tier30_probability",
            "tier90_probability",
        )
    ) or not np.all(arrays["outer_score_count"] == 1):
        raise ValueError("outer-fold transport probabilities or score counts are invalid")
    patient_ids = batch.patient_ids.astype(str)
    record_ids = batch.record_ids.astype(str)
    global_indices = np.arange(batch.size, dtype=np.int64)
    audits = [
        _compact_audit(dict(audit), patient_ids, record_ids, global_indices)
        for audit in result.fit_audits
    ]
    components = Counter(row.get("component") for row in audits)
    if components != Counter(_AUDIT_MULTIPLICITY):
        raise ValueError("outer-fold transport audit multiplicity is invalid")
    patient_metrics = []
    for raw in result.per_patient_metrics:
        row = _json_value(dict(raw))
        values = row.pop("source_indices", None)
        if not isinstance(values, list) or not values:
            raise ValueError("outer-fold patient metric source provenance is incomplete")
        row["source_provenance"] = _source_identity_summary(values)
        patient_metrics.append(row)
    return {
        **arrays,
        "outer_fold": fold,
        "continuous_selection": _json_value(result.continuous_selection),
        "tier30_selection": _json_value(result.tier30_selection),
        "selection_source": str(result.selection_source),
        "selection_patients": [str(value) for value in result.selection_patients],
        "outer_held_patients": [str(value) for value in result.outer_held_patients],
        "per_patient_metrics": patient_metrics,
        "fit_audits": audits,
    }


def _outer_fold_paths(staging: Path, fold: int) -> dict[str, Path]:
    staging = Path(staging).resolve()
    if isinstance(fold, bool) or not isinstance(fold, (int, np.integer)) or int(fold) not in range(5):
        raise ValueError("outer-fold transaction fold must be 0..4")
    return {
        "npz": staging / f"fold_{int(fold)}.npz",
        "json": staging / f"fold_{int(fold)}.json",
        "complete": staging / f"fold_{int(fold)}.complete.json",
    }


def _write_outer_fold_transaction(
    staging: Path, fold: int, compact: dict, identity: dict, resource=None
) -> dict:
    paths = _outer_fold_paths(staging, fold)
    staging = Path(staging).resolve()
    staging.mkdir(parents=True, exist_ok=True)
    if any(path.exists() for path in paths.values()):
        raise ValueError("outer-fold transaction already exists")
    if set(compact) != set(_OUTER_FOLD_ARRAY_FIELDS) | set(_OUTER_FOLD_METADATA_FIELDS):
        raise ValueError("outer-fold transaction compact schema is invalid")
    if compact["outer_fold"] != int(fold):
        raise ValueError("outer-fold transaction fold mismatch")
    if not isinstance(identity, dict) or set(identity) != {"input_token", "manifest_token"}:
        raise ValueError("outer-fold transaction identity is invalid")
    if any(not isinstance(value, str) or len(value) != 64 for value in identity.values()):
        raise ValueError("outer-fold transaction identity token is invalid")
    arrays = {name: np.asarray(compact[name]) for name in _OUTER_FOLD_ARRAY_FIELDS}
    if any(value.ndim != 1 or value.dtype.hasobject for value in arrays.values()):
        raise ValueError("outer-fold transaction arrays are unsafe")
    npz_tmp = paths["npz"].with_name(f".{paths['npz'].name}.tmp")
    json_tmp = paths["json"].with_name(f".{paths['json'].name}.tmp")
    try:
        with npz_tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        metadata = {
            "format_version": 1,
            "outer_fold": int(fold),
            "identity": dict(identity),
            **{name: compact[name] for name in _OUTER_FOLD_METADATA_FIELDS if name != "outer_fold"},
        }
        encoded = json.dumps(
            _json_value(metadata), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        if len(encoded) > _MAX_OUTER_FOLD_JSON_BYTES:
            raise ValueError("outer-fold transaction metadata exceeds its limit")
        with json_tmp.open("wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        npz_tmp.replace(paths["npz"])
        json_tmp.replace(paths["json"])
        marker = {
            "format_version": 1,
            "outer_fold": int(fold),
            "identity": dict(identity),
            "resource": {
                "peak_rss_bytes": int(
                    (resource or {}).get("peak_rss_bytes", 0)
                ),
                "sample_count": int((resource or {}).get("sample_count", 0)),
            },
            "payloads": {
                "npz": stream_fingerprint(paths["npz"]),
                "json": stream_fingerprint(paths["json"]),
            },
        }
        _atomic_write_json(paths["complete"], marker)
        return marker
    finally:
        for temporary in (npz_tmp, json_tmp):
            if temporary.exists():
                temporary.unlink()


def _bounded_snapshot(path: Path, expected: dict, limit: int, context: str) -> bytes:
    path = Path(path).resolve()
    if Path(expected.get("path", "")).resolve() != path:
        raise ValueError(f"{context} path does not match its fingerprint")
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        if before.st_size != expected.get("size_bytes") or before.st_size < 0 or before.st_size > limit:
            raise ValueError(f"{context} fingerprint size is invalid")
        snapshot = source.read(limit + 1)
        after = os.fstat(source.fileno())
    if (
        len(snapshot) != before.st_size
        or len(snapshot) > limit
        or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        or hashlib.sha256(snapshot).hexdigest() != expected.get("sha256")
    ):
        raise ValueError(f"{context} fingerprint or immutable snapshot is invalid")
    if stream_fingerprint(path) != expected:
        raise ValueError(f"{context} changed after immutable snapshot load")
    return snapshot


def _load_outer_fold_transaction(staging: Path, fold: int, expected_identity: dict) -> dict:
    paths = _outer_fold_paths(staging, fold)
    marker = json.loads(paths["complete"].read_text(encoding="utf-8"))
    if (
        not isinstance(marker, dict)
        or set(marker)
        != {"format_version", "outer_fold", "identity", "resource", "payloads"}
        or marker["format_version"] != 1
        or marker["outer_fold"] != int(fold)
        or marker["identity"] != expected_identity
        or not isinstance(marker["resource"], dict)
        or set(marker["resource"]) != {"peak_rss_bytes", "sample_count"}
        or any(
            type(marker["resource"][name]) is not int
            or marker["resource"][name] < 0
            for name in ("peak_rss_bytes", "sample_count")
        )
        or not isinstance(marker["payloads"], dict)
        or set(marker["payloads"]) != {"npz", "json"}
    ):
        raise ValueError("outer-fold transaction marker is invalid")
    json_snapshot = _bounded_snapshot(
        paths["json"], marker["payloads"]["json"], _MAX_OUTER_FOLD_JSON_BYTES,
        "outer-fold transaction metadata",
    )
    metadata = json.loads(json_snapshot.decode("utf-8"))
    if (
        not isinstance(metadata, dict)
        or set(metadata) != {"format_version", "outer_fold", "identity", *(
            name for name in _OUTER_FOLD_METADATA_FIELDS if name != "outer_fold"
        )}
        or metadata["format_version"] != 1
        or metadata["outer_fold"] != int(fold)
        or metadata["identity"] != expected_identity
    ):
        raise ValueError("outer-fold transaction metadata schema is invalid")
    npz_snapshot = _bounded_snapshot(
        paths["npz"], marker["payloads"]["npz"], _MAX_FROZEN_NPZ_FILE_BYTES,
        "outer-fold transaction array payload",
    )
    with zipfile.ZipFile(io.BytesIO(npz_snapshot), "r") as archive:
        members = archive.infolist()
        if (
            len(members) != len(_OUTER_FOLD_ARRAY_FIELDS)
            or {member.filename for member in members}
            != {f"{name}.npy" for name in _OUTER_FOLD_ARRAY_FIELDS}
            or any(member.is_dir() or member.flag_bits & 0x1 for member in members)
            or any(member.file_size > _MAX_FROZEN_NPZ_MEMBER_BYTES for member in members)
            or sum(member.file_size for member in members) > _MAX_FROZEN_NPZ_UNCOMPRESSED_BYTES
        ):
            raise ValueError("outer-fold transaction NPZ schema is unsafe")
        for member in members:
            with archive.open(member, "r") as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    _shape, _order, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version in {(2, 0), (3, 0)}:
                    _shape, _order, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("outer-fold transaction NPY version is unsupported")
                if dtype.hasobject:
                    raise ValueError("outer-fold transaction object arrays are forbidden")
    with np.load(io.BytesIO(npz_snapshot), allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in _OUTER_FOLD_ARRAY_FIELDS}
    rows = arrays["outer_source_indices"].size
    if rows < 1 or any(value.ndim != 1 or value.size != rows for value in arrays.values()):
        raise ValueError("outer-fold transaction arrays are not aligned")
    if Counter(row.get("component") for row in metadata["fit_audits"]) != Counter(_AUDIT_MULTIPLICITY):
        raise ValueError("outer-fold transaction audit multiplicity is invalid")
    return {
        **arrays,
        "outer_fold": int(fold),
        **{name: metadata[name] for name in _OUTER_FOLD_METADATA_FIELDS if name != "outer_fold"},
    }


def _worker_input_paths(args) -> dict[str, str]:
    return {
        "train_data": str(Path(args.train_data).resolve()),
        "train_durations": str(Path(args.train_durations).resolve()),
        "train_events_csv": str(Path(args.train_events_csv).resolve()),
    }


def _worker_input_token(args) -> str:
    return freeze_token({"inputs": _fingerprint_group(_worker_input_paths(args))})


def _manifest_token(manifest: dict) -> str:
    return freeze_token({"manifest": manifest})


def _valid_sha256_token(value) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return True


def _validated_worker_staging(args, *, require_fold: bool) -> Path:
    if type(args.random_state) is not int or args.random_state != FORMAL_RANDOM_STATE:
        raise ValueError("worker random_state must be 42")
    if min(args.n_estimators, args.max_depth, args.inference_chunk_rows) < 1:
        raise ValueError("worker model and resource parameters must be positive")
    output_kind = getattr(args, "worker_output_kind", "formal")
    if output_kind == "formal":
        registered = Path(
            getattr(args, "_registered_formal_output_directory", None)
            or registered_formal_output_directory()
        ).resolve()
    elif output_kind == "ram_benchmark":
        registered = Path(
            getattr(args, "_registered_benchmark_output_directory", None)
            or registered_ram_benchmark_output_directory()
        ).resolve()
    else:
        raise ValueError("worker output kind is invalid")
    output = Path(args.output_dir).resolve()
    if output != registered:
        raise ValueError("worker output directory is not the registered formal output")
    staging = Path(args.outer_fold_staging).resolve()
    if staging != (output / ".outer-fold-staging").resolve():
        raise ValueError("worker staging must be the registered output staging directory")
    if require_fold and (
        isinstance(args.outer_fold, bool)
        or not isinstance(args.outer_fold, (int, np.integer))
        or int(args.outer_fold) not in range(5)
    ):
        raise ValueError("worker outer fold must be 0..4")
    if not _valid_sha256_token(args.expected_input_token):
        raise ValueError("worker input token is invalid")
    if require_fold and not _valid_sha256_token(args.expected_manifest_token):
        raise ValueError("worker manifest token is invalid")
    return staging


def _prepare_paths(staging: Path) -> dict[str, Path]:
    staging = Path(staging).resolve()
    return {
        "payload": staging / "prepare.json",
        "complete": staging / "prepare.complete.json",
        "failure": staging / "prepare.failure.json",
    }


def _write_prepare_transaction(staging: Path, manifest: dict, input_token: str, monitor) -> dict:
    paths = _prepare_paths(staging)
    staging = Path(staging).resolve()
    staging.mkdir(parents=True, exist_ok=True)
    if any(path.exists() for path in paths.values()):
        raise ValueError("prepare transaction already exists")
    manifest_token = _manifest_token(manifest)
    payload = {
        "format_version": 1,
        "input_token": input_token,
        "manifest_token": manifest_token,
        "manifest": manifest,
        "peak_rss_bytes": int(getattr(monitor, "peak_rss_bytes", 0)),
        "resource_sample_count": int(getattr(monitor, "sample_count", 0)),
        "access_audit": {
            "dev_loaded": False,
            "eval_loaded": False,
            "historical_metrics_loaded": False,
        },
    }
    _atomic_write_json(paths["payload"], payload)
    marker = {
        "format_version": 1,
        "input_token": input_token,
        "manifest_token": manifest_token,
        "resource": {
            "peak_rss_bytes": int(getattr(monitor, "peak_rss_bytes", 0)),
            "sample_count": int(getattr(monitor, "sample_count", 0)),
        },
        "payload": stream_fingerprint(paths["payload"]),
    }
    _atomic_write_json(paths["complete"], marker)
    return marker


def _load_prepare_transaction(staging: Path, expected_input_token: str) -> dict:
    paths = _prepare_paths(staging)
    marker = json.loads(paths["complete"].read_text(encoding="utf-8"))
    if (
        not isinstance(marker, dict)
        or set(marker)
        != {"format_version", "input_token", "manifest_token", "resource", "payload"}
        or marker["format_version"] != 1
        or marker["input_token"] != expected_input_token
        or not _valid_sha256_token(marker["manifest_token"])
        or not isinstance(marker["resource"], dict)
        or set(marker["resource"]) != {"peak_rss_bytes", "sample_count"}
        or any(
            type(marker["resource"][name]) is not int
            or marker["resource"][name] < 0
            for name in ("peak_rss_bytes", "sample_count")
        )
    ):
        raise ValueError("prepare transaction marker is invalid")
    snapshot = _bounded_snapshot(
        paths["payload"], marker["payload"], _MAX_OUTER_FOLD_JSON_BYTES,
        "prepare transaction",
    )
    payload = json.loads(snapshot.decode("utf-8"))
    if (
        not isinstance(payload, dict)
        or set(payload) != {
            "format_version", "input_token", "manifest_token", "manifest",
            "peak_rss_bytes", "resource_sample_count", "access_audit",
        }
        or payload["format_version"] != 1
        or payload["input_token"] != expected_input_token
        or payload["manifest_token"] != marker["manifest_token"]
        or _manifest_token(payload["manifest"]) != marker["manifest_token"]
        or payload["access_audit"] != {
            "dev_loaded": False,
            "eval_loaded": False,
            "historical_metrics_loaded": False,
        }
    ):
        raise ValueError("prepare transaction payload is invalid")
    return payload


def _write_worker_failure(
    staging: Path,
    stage: str,
    category: str,
    error_type: str,
    message: str,
    input_token: str,
) -> dict:
    staging = Path(staging).resolve()
    staging.mkdir(parents=True, exist_ok=True)
    if stage != "prepare" or category != "input_validation":
        raise ValueError("worker failure category is invalid")
    if not _valid_sha256_token(input_token):
        raise ValueError("worker failure input token is invalid")
    payload = {
        "format_version": 1,
        "stage": stage,
        "category": category,
        "error_type": str(error_type),
        "message": str(message),
        "input_token": input_token,
    }
    path = _prepare_paths(staging)["failure"]
    if path.exists():
        raise ValueError("worker failure marker already exists")
    _atomic_write_json(path, payload)
    return payload


def _load_worker_failure(staging: Path, stage: str, expected_input_token: str) -> dict:
    if stage != "prepare":
        raise ValueError("worker failure stage is invalid")
    path = _prepare_paths(staging)["failure"]
    snapshot = path.read_bytes()
    if len(snapshot) > 64 * 1024:
        raise ValueError("worker failure marker exceeds its size limit")
    payload = json.loads(snapshot.decode("utf-8"))
    if (
        not isinstance(payload, dict)
        or set(payload)
        != {
            "format_version", "stage", "category", "error_type", "message",
            "input_token",
        }
        or payload["format_version"] != 1
        or payload["stage"] != stage
        or payload["category"] != "input_validation"
        or payload["input_token"] != expected_input_token
        or not isinstance(payload["error_type"], str)
        or not payload["error_type"]
        or not isinstance(payload["message"], str)
        or not payload["message"]
    ):
        raise ValueError("worker failure marker is invalid")
    return payload


def _run_one_outer_fold(inputs, config, fold):
    from .optimized_pipeline.nested_oof_v16 import run_outer_fold

    return run_outer_fold(
        inputs["batch"], inputs["events"], inputs["durations"],
        inputs["fold_manifest"], int(fold), config, _real_model_factories(),
    )


def _worker_monitor_call(operation):
    monitor = require_resource_monitor()
    primary = None
    try:
        monitor.start()
        return operation(monitor)
    except BaseException as error:
        primary = error
    finally:
        try:
            _stop_monitor(monitor)
        except BaseException as stop_error:
            if primary is None:
                raise
            raise ExceptionGroup(
                "v16 worker and monitor shutdown failed", [primary, stop_error]
            )
    if primary is not None:
        raise primary


def _run_prepare_worker(args) -> int:
    staging = _validated_worker_staging(args, require_fold=False)
    current_input_token = _worker_input_token(args)
    if current_input_token != args.expected_input_token:
        raise ValueError("prepare worker input fingerprint changed")

    def operation(monitor):
        try:
            inputs = validate_train_inputs(args)
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
            raise WorkerInputValidationError(
                str(error), error_type=type(error).__name__
            ) from error
        monitor.sample("prepare_validated")
        if _worker_input_token(args) != args.expected_input_token:
            raise ValueError("prepare worker input fingerprint changed during validation")
        _write_prepare_transaction(
            staging, inputs["fold_manifest"], args.expected_input_token, monitor
        )
        return 0

    return _worker_monitor_call(operation)


def _run_prepare_worker_entry(args) -> int:
    try:
        return _run_prepare_worker(args)
    except WorkerInputValidationError as error:
        staging = _validated_worker_staging(args, require_fold=False)
        _write_worker_failure(
            staging,
            "prepare",
            "input_validation",
            error.error_type,
            str(error),
            args.expected_input_token,
        )
        return 2


def _run_outer_fold_worker(args) -> int:
    staging = _validated_worker_staging(args, require_fold=True)
    current_input_token = _worker_input_token(args)
    if current_input_token != args.expected_input_token:
        raise ValueError("outer-fold worker input fingerprint changed")

    def operation(monitor):
        inputs = validate_train_inputs(args)
        manifest_token = _manifest_token(inputs["fold_manifest"])
        if manifest_token != args.expected_manifest_token:
            raise ValueError("outer-fold worker manifest fingerprint changed")
        monitor.sample(f"outer_fold_{int(args.outer_fold)}_before")
        config = NestedV16Config(
            random_state=args.random_state,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            inference_chunk_rows=args.inference_chunk_rows,
        )
        result = _run_one_outer_fold(inputs, config, int(args.outer_fold))
        compact = compact_outer_fold_result(
            result, inputs["batch"], inputs["fold_manifest"]
        )
        monitor.sample(f"outer_fold_{int(args.outer_fold)}_after")
        _write_outer_fold_transaction(
            staging,
            int(args.outer_fold),
            compact,
            {
                "input_token": args.expected_input_token,
                "manifest_token": args.expected_manifest_token,
            },
            {
                "peak_rss_bytes": int(monitor.peak_rss_bytes),
                "sample_count": int(monitor.sample_count),
            },
        )
        return 0

    return _worker_monitor_call(operation)


def combine_compact_outer_fold_results(results: list[dict], manifest: dict) -> dict:
    """Combine validated compact fold transactions without expanding row audits."""
    from .optimized_pipeline import nested_oof_v16 as nested

    if not isinstance(results, list) or len(results) != 5:
        raise ValueError("compact outer-fold results must contain exactly five folds")
    if any(not isinstance(result, dict) for result in results):
        raise ValueError("compact outer-fold result must be a mapping")
    if {result.get("outer_fold") for result in results} != set(range(5)):
        raise ValueError("compact outer-fold results must cover folds 0..4 exactly once")
    restored = []
    for compact in sorted(results, key=lambda value: value["outer_fold"]):
        if set(compact) != set(_OUTER_FOLD_ARRAY_FIELDS) | set(_OUTER_FOLD_METADATA_FIELDS):
            raise ValueError("compact outer-fold result schema is invalid")
        arrays = {name: np.asarray(compact[name]) for name in _OUTER_FOLD_ARRAY_FIELDS}
        rows = arrays["outer_source_indices"].size
        if (
            rows < 1
            or any(value.ndim != 1 or value.size != rows for value in arrays.values())
            or any(value.dtype.hasobject for value in arrays.values())
        ):
            raise ValueError("compact outer-fold result arrays are invalid")
        components = Counter(
            audit.get("component")
            for audit in compact["fit_audits"]
            if isinstance(audit, dict)
        )
        if components != Counter(_AUDIT_MULTIPLICITY):
            raise ValueError("compact outer-fold result audit multiplicity is invalid")
        restored.append(
            nested.OuterFoldResult(
                outer_fold=int(compact["outer_fold"]),
                outer_source_indices=arrays["outer_source_indices"].astype(np.int64, copy=False),
                outer_patient_ids=arrays["outer_patient_ids"].astype(str),
                outer_record_ids=arrays["outer_record_ids"].astype(str),
                outer_starts_seconds=arrays["outer_starts_seconds"].astype(np.float64, copy=False),
                continuous_prediction=arrays["continuous_prediction"].astype(np.float32, copy=False),
                tier10_probability=arrays["tier10_probability"].astype(np.float32, copy=False),
                tier30_probability=arrays["tier30_probability"].astype(np.float32, copy=False),
                tier90_probability=arrays["tier90_probability"].astype(np.float32, copy=False),
                continuous_selection=compact["continuous_selection"],
                tier30_selection=compact["tier30_selection"],
                selection_source=compact["selection_source"],
                selection_patients=list(compact["selection_patients"]),
                outer_held_patients=list(compact["outer_held_patients"]),
                outer_score_count=arrays["outer_score_count"].astype(np.int8, copy=False),
                per_patient_metrics=list(compact["per_patient_metrics"]),
                fit_audits=list(compact["fit_audits"]),
            )
        )
    return nested.combine_outer_fold_results(restored, manifest)


def _worker_common_command(args, mode: str, staging: Path, input_token: str) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        mode,
        "--train-data", str(Path(args.train_data).resolve()),
        "--train-durations", str(Path(args.train_durations).resolve()),
        "--train-events-csv", str(Path(args.train_events_csv).resolve()),
        "--output-dir", str(Path(args.output_dir).resolve()),
        "--outer-fold-staging", str(Path(staging).resolve()),
        "--expected-input-token", input_token,
        "--random-state", str(int(args.random_state)),
        "--n-estimators", str(int(args.n_estimators)),
        "--max-depth", str(int(args.max_depth)),
        "--inference-chunk-rows", str(int(args.inference_chunk_rows)),
    ]


def _execute_worker_command(command: list[str]):
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        creationflags=creationflags,
    )


def _worker_failure(context: str, result) -> RuntimeError:
    stderr = str(getattr(result, "stderr", ""))[-8192:].strip()
    stdout = str(getattr(result, "stdout", ""))[-8192:].strip()
    detail = stderr or stdout or "no worker output"
    return RuntimeError(
        f"{context} worker failed with exit code {int(result.returncode)}: {detail}"
    )


def _run_isolated_nested_oof(args, monitor) -> tuple[dict, dict]:
    """Run prepare plus five outer folds sequentially in fresh processes."""
    registered = Path(
        getattr(args, "_registered_formal_output_directory", None)
        or registered_formal_output_directory()
    ).resolve()
    output = Path(args.output_dir).resolve()
    if output != registered:
        raise ValueError("isolated orchestrator output is not the registered formal output")
    if type(args.random_state) is not int or args.random_state != FORMAL_RANDOM_STATE:
        raise ValueError("isolated orchestrator random_state must be 42")
    staging = (output / ".outer-fold-staging").resolve()
    supplied_staging = getattr(args, "outer_fold_staging", None)
    if supplied_staging is not None and Path(supplied_staging).resolve() != staging:
        raise ValueError("isolated orchestrator staging path is invalid")
    staging.mkdir(parents=True, exist_ok=True)
    if any(staging.iterdir()):
        raise ValueError("isolated orchestrator staging directory is not empty")
    input_token = _worker_input_token(args)
    supplied_token = getattr(args, "expected_input_token", input_token)
    if supplied_token != input_token:
        raise ValueError("isolated orchestrator input fingerprint changed")
    prepare_command = _worker_common_command(
        args, "__prepare_outer_folds__", staging, input_token
    )
    monitor.sample("before_prepare_worker")
    prepared_result = _execute_worker_command(prepare_command)
    monitor.sample("after_prepare_worker")
    if prepared_result.returncode == 2:
        failure = _load_worker_failure(staging, "prepare", input_token)
        raise WorkerInputValidationError(
            failure["message"], error_type=failure["error_type"]
        )
    if prepared_result.returncode != 0:
        raise _worker_failure("prepare", prepared_result)
    prepared = _load_prepare_transaction(staging, input_token)
    supplied_manifest = getattr(args, "expected_manifest_token", prepared["manifest_token"])
    if supplied_manifest != prepared["manifest_token"]:
        raise ValueError("isolated orchestrator manifest fingerprint changed")
    identity = {
        "input_token": input_token,
        "manifest_token": prepared["manifest_token"],
    }
    compact_results = []
    transactions = {
        "prepare": json.loads(
            _prepare_paths(staging)["complete"].read_text(encoding="utf-8")
        ),
        "folds": [],
    }
    for fold in range(5):
        command = _worker_common_command(
            args, "__run_outer_fold__", staging, input_token
        ) + [
            "--outer-fold", str(fold),
            "--expected-manifest-token", prepared["manifest_token"],
        ]
        monitor.sample(f"before_outer_fold_worker:{fold}")
        result = _execute_worker_command(command)
        monitor.sample(f"after_outer_fold_worker:{fold}")
        if result.returncode != 0:
            raise _worker_failure(f"outer fold {fold}", result)
        compact_results.append(
            _load_outer_fold_transaction(staging, fold, identity)
        )
        transactions["folds"].append(
            json.loads(
                _outer_fold_paths(staging, fold)["complete"].read_text(
                    encoding="utf-8"
                )
            )
        )
    combined = combine_compact_outer_fold_results(
        compact_results, prepared["manifest"]
    )
    combined["isolated_worker_transactions"] = transactions
    return combined, prepared


def _cleanup_outer_fold_staging(output: Path) -> None:
    output = Path(output).resolve()
    staging = (output / ".outer-fold-staging").resolve()
    if staging.parent != output or staging.name != ".outer-fold-staging":
        raise ValueError("outer-fold staging cleanup target is invalid")
    if not staging.exists():
        return
    allowed = {"prepare.json", "prepare.complete.json", "prepare.failure.json"}
    allowed.update(
        f"fold_{fold}{suffix}"
        for fold in range(5)
        for suffix in (".npz", ".json", ".complete.json")
    )
    entries = list(staging.iterdir())
    if any(not entry.is_file() or entry.name not in allowed for entry in entries):
        raise ValueError("outer-fold staging contains an unexpected cleanup target")
    for entry in entries:
        entry.unlink()
    staging.rmdir()


def _minimal_rejection_manifest(args, status: str, reason: str, *, runtime_seconds=0.0,
                                monitor=None, input_fingerprints=None, input_errors=None) -> dict:
    return {
        "format_version": 1,
        "status": status,
        "accepted": False,
        "reason": str(reason),
        "command": _formal_command(args),
        "runtime_seconds": float(runtime_seconds),
        "peak_rss_bytes": int(getattr(monitor, "peak_rss_bytes", 0)),
        "resource_samples": {
            "count": int(getattr(monitor, "sample_count", 0)),
            "boundaries": list(getattr(monitor, "boundaries", [])),
        },
        "access_audit": {"dev_loaded": False, "eval_loaded": False, "historical_metrics_loaded": False},
        "input_fingerprints": input_fingerprints or {},
        "input_fingerprint_errors": input_errors or {},
    }


def _aggregate_peak_rss_bytes(monitor, combined) -> int:
    peak = int(getattr(monitor, "peak_rss_bytes", 0))
    transactions = (combined or {}).get("isolated_worker_transactions") or {}
    markers = [transactions.get("prepare")]
    folds = transactions.get("folds")
    if isinstance(folds, list):
        markers.extend(folds)
    for marker in markers:
        resource = marker.get("resource") if isinstance(marker, dict) else None
        value = resource.get("peak_rss_bytes") if isinstance(resource, dict) else None
        if type(value) is int and value >= 0:
            peak = max(peak, value)
    return peak


def _build_frozen_protocol(output: Path, args, status: str, accepted: bool, checks: dict, *, runtime_seconds=0.0, monitor=None, combined=None, reason=None) -> dict:
    environment_path = output / "environment_versions.json"
    _write_json(environment_path, _environment_versions())
    source = {str(path.relative_to(Path(__file__).resolve().parent)).replace("\\", "/"): path for path in source_dependency_paths()}
    inputs = {
        "train_data": args.train_data,
        "train_durations": args.train_durations,
        "train_events_csv": args.train_events_csv,
    }
    outputs = {
        name: output / name
        for name in (
            "nested_oof_continuous_predictions.npz",
            "nested_oof_tier_probabilities.npz",
            "nested_oof_selection.json",
            "nested_oof_metrics.json",
            "per_fold_metrics.csv",
            "per_patient_metrics.csv",
            "continuous_calibration.json",
        )
    }
    model_paths = {path.name: path for path in sorted(output.glob("*.ubj"))}
    protocol = {
        "format_version": 1,
        "status": status,
        "accepted": accepted,
        "reason": reason,
        "checks": checks,
        "command": _formal_command(args),
        "random_state": int(args.random_state),
        "formal_output_directory": str(output.resolve()),
        "model_parameters": {
            "n_estimators": int(args.n_estimators),
            "max_depth": int(args.max_depth),
            "inference_chunk_rows": int(args.inference_chunk_rows),
        },
        "runtime_seconds": float(runtime_seconds),
        "peak_rss_bytes": _aggregate_peak_rss_bytes(monitor, combined),
        "resource_samples": {"count": int(getattr(monitor, "sample_count", 0)), "boundaries": list(getattr(monitor, "boundaries", []))},
        "candidate_protocol": _candidate_protocol(),
        "fit_isolation_audits": _per_fold_fit_isolation_audits(combined or {}),
        "isolated_worker_execution": {
            "format_version": 1,
            "mode": "sequential_process_isolation",
            **((combined or {}).get("isolated_worker_transactions") or {}),
        },
        "access_audit": {"dev_loaded": False, "eval_loaded": False, "historical_metrics_loaded": False},
        "groups": {
            "source": _fingerprint_group(source),
            "inputs": _fingerprint_group(inputs),
            "fold_manifest": _fingerprint_group({"patient_fold_manifest.json": output / "patient_fold_manifest.json"}),
            "environment": _fingerprint_group({"environment_versions.json": environment_path}),
            "outputs": _fingerprint_group(outputs),
            "models": _fingerprint_group(model_paths) if model_paths else {},
        },
    }
    protocol["artifact_paths"] = {
        group: {name: item["path"] for name, item in items.items()}
        for group, items in protocol["groups"].items()
    }
    protocol["freeze_token"] = freeze_token(protocol)
    return protocol


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({str(key) for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ["status"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_value(row.get(key)) for key in fields})


def validate_train_inputs(args) -> dict:
    if min(args.n_estimators, args.max_depth, args.inference_chunk_rows) < 1:
        raise ValueError("model and resource parameters must be positive")
    batch = WindowBatch.from_npz(Path(args.train_data).resolve())
    duration_payload = json.loads(Path(args.train_durations).read_text(encoding="utf-8"))
    durations = {}
    owners = {}
    for identity, seconds in duration_payload.items():
        parts = str(identity).split("::")
        if len(parts) < 3:
            raise ValueError(f"cannot parse duration identity: {identity}")
        patient = "::".join(parts[:2])
        record = "::".join(parts[2:])
        duration = float(seconds)
        if record in durations or not np.isfinite(duration) or duration <= 0.0:
            raise ValueError("duration records must be unique, finite, and positive")
        durations[record] = duration
        owners[record] = patient
    batch_records = set(batch.record_ids)
    if batch_records != set(durations):
        raise ValueError("duration records do not exactly match train data")
    if any(owners[str(record)] != str(patient) for patient, record in zip(batch.patient_ids, batch.record_ids)):
        raise ValueError("duration patient identity does not match train data")
    events = []
    observed_splits = set()
    with Path(args.train_events_csv).resolve().open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"split", "patient_id", "record_id", "start_seconds", "stop_seconds"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("event CSV is missing required columns")
        for row in reader:
            split = str(row["split"]).strip()
            observed_splits.add(split)
            if split != "train":
                continue
            start, stop = float(row["start_seconds"]), float(row["stop_seconds"])
            record, patient = str(row["record_id"]), str(row["patient_id"])
            if record not in durations or owners[record] != patient:
                raise ValueError("event identity does not match train data")
            if not np.isfinite([start, stop]).all() or start < 0.0 or stop <= start or stop > durations[record]:
                raise ValueError("event interval is invalid")
            events.append({"patient_id": patient, "record_id": record, "interval": Interval(record, start, stop)})
    if observed_splits != {"train"}:
        raise ValueError("event CSV split must be exactly train")
    if not events:
        raise ValueError("train event CSV must contain events")
    patient_statistics = _patient_fold_statistics(
        batch, durations, events, NestedV16Config(random_state=args.random_state)
    )
    manifest = build_nested_fold_manifest(patient_statistics, outer_folds=5, inner_folds=4)
    return {"batch": batch, "durations": durations, "events": events, "fold_manifest": manifest}


def _training_target(batch, durations, events):
    from .optimized_pipeline import nested_oof_v16 as nested

    return nested._direct_burden_module().trailing_burden_target(
        batch.patient_ids, batch.record_ids, batch.starts_seconds,
        durations, nested._event_rows_for_target(events),
    )


def _patient_fold_statistics(batch, durations, events, config):
    target = _training_target(batch, durations, events)
    references = _reference_notifications(
        batch.patient_ids, batch.record_ids, batch.starts_seconds, target, config
    )
    record_owner = {
        str(record): str(patient)
        for patient, record in zip(batch.patient_ids, batch.record_ids)
    }
    tier30_by_patient = {patient: 0 for patient in set(batch.patient_ids)}
    tier10_by_patient = {patient: 0 for patient in set(batch.patient_ids)}
    for notification in references["tier30"]:
        tier30_by_patient[record_owner[notification.record_id]] += 1
    for notification in references["tier10"]:
        tier10_by_patient[record_owner[notification.record_id]] += 1
    patient_statistics = {}
    for patient in sorted(set(batch.patient_ids)):
        patient_records = sorted(set(batch.record_ids[batch.patient_ids == patient]))
        patient_statistics[str(patient)] = {
            "tier30": tier30_by_patient[str(patient)],
            "tier10": tier10_by_patient[str(patient)],
            "seconds": sum(durations[str(record)] for record in patient_records),
            "records": len(patient_records),
        }
    return patient_statistics


def run_nested_oof(inputs, config):
    """Run all five outer folds through the reviewed v16 library."""
    from .optimized_pipeline.nested_oof_v16 import combine_outer_fold_results, run_outer_fold

    factories = _real_model_factories()
    results = [
        run_outer_fold(inputs["batch"], inputs["events"], inputs["durations"], inputs["fold_manifest"], fold, config, factories)
        for fold in range(5)
    ]
    return combine_outer_fold_results(results, inputs["fold_manifest"])


def _real_model_factories():
    from . import train_tusz_burden_head as burden_sampling
    from . import train_tusz_direct_burden_regression as direct
    from . import train_tusz_tiered_burden_heads as tiers

    def fit_continuous(features, target, patient_ids, config):
        labels = (np.asarray(target) > 0.0).astype(np.int8)
        selected, weights, _ = burden_sampling.sample_patient_occupancy_rows(
            labels, patient_ids, 500, 100, config.random_state
        )
        args = SimpleNamespace(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            random_state=config.random_state,
        )
        return direct._fit_regressor(np.asarray(features)[selected], np.asarray(target)[selected], weights, args)

    def fit_tier(features, target, patient_ids, sampler, config):
        output = {}
        for index, (name, level) in enumerate(zip(tiers.TIER_NAMES, tiers.TIER_LEVELS)):
            labels = (np.asarray(target) + 1e-9 >= level).astype(np.int8)
            if sampler == "baseline_sampler":
                selected = tiers.sample_patient_rows(labels, patient_ids, 1000, config.random_state + 100 * index)
            else:
                selected = np.arange(labels.size, dtype=np.int64)
            weight, _ = tiers.balanced_class_weight(labels[selected])
            model = tiers._create_classifier(labels[selected], config.random_state + 100 * index, config.n_estimators, config.max_depth, weight)
            model.fit(np.asarray(features)[selected], labels[selected])
            output[name] = model
        return output

    return ModelFactories(
        fit_v11_oof=fit_v11_oof_adapter,
        fit_v11_final=fit_v11_final_adapter,
        score_v11=score_v11_adapter,
        make_calibrator=make_platt_calibrator,
        fit_continuous=fit_continuous,
        fit_tier=fit_tier,
    )


def _full_train_targets_and_features(inputs, fold_ids, config, factories):
    from .optimized_pipeline import nested_oof_v16 as nested

    batch = inputs["batch"]
    labels = np.asarray(batch.labels, dtype=np.int8)
    raw, _ = factories.fit_v11_oof(batch, labels, fold_ids, config)
    calibrator = factories.make_calibrator()
    fitted = calibrator.fit(raw, labels)
    if fitted is not None:
        calibrator = fitted
    calibrated = np.asarray(calibrator.transform(raw), dtype=float)
    direct = nested._direct_burden_module()
    target = direct.trailing_burden_target(
        batch.patient_ids, batch.record_ids, batch.starts_seconds,
        inputs["durations"], nested._event_rows_for_target(inputs["events"]),
    )
    continuous_features = direct.causal_probability_history_features(
        batch.patient_ids, batch.record_ids, batch.starts_seconds, calibrated
    )
    tier_features = direct.causal_probability_history_features(
        batch.patient_ids, batch.record_ids, batch.starts_seconds, raw
    )
    return {
        "continuous_features": continuous_features,
        "tier_features": tier_features,
        "target": np.asarray(target),
        "raw_probability": np.asarray(raw),
    }


def _final_training_arrays(inputs, combined, config):
    from .optimized_pipeline import nested_oof_v16 as nested

    batch = inputs["batch"]
    fold_ids = row_fold_ids(batch.patient_ids, inputs["fold_manifest"]["outer_assignment"])
    factories = _real_model_factories()
    prepared = _full_train_targets_and_features(inputs, fold_ids, config, factories)
    target = prepared["target"]
    tier_features = prepared["tier_features"]
    tier_choice = combined["stable_selection"]["tier30"]
    episode_indices = np.arange(batch.size, dtype=np.int64)
    if tier_choice["model_candidate"] == "episode_hard_negative_sampler":
        crossings = nested._upward_crossings(batch.record_ids, batch.starts_seconds, target)
        baseline_raw, _ = fit_candidate_tier_probabilities(
            tier_features, target, batch.patient_ids, fold_ids,
            "baseline_sampler", np.full(batch.size, 0.5, dtype=np.float32),
            {"record_ids": batch.record_ids, "starts_seconds": batch.starts_seconds,
             "crossing_times_by_record": crossings, "outer_fold": 0},
            config, factories,
        )
        episode_indices, _ = episode_hard_negative_indices(
            batch.patient_ids, batch.record_ids, batch.starts_seconds, target,
            baseline_raw[:, 1], crossings,
            {"cross_fitted": True, "training_patients": sorted(set(batch.patient_ids))},
            maximum_rows_per_patient=1500, random_state=config.random_state,
        )
    return {
        "continuous_features": prepared["continuous_features"],
        "tier_features": tier_features,
        "target": target,
        "patient_ids": batch.patient_ids,
        "tier30_episode_indices": episode_indices,
    }


def fit_final_models(combined, inputs, config) -> dict[str, object]:
    from .optimized_pipeline.continuous_calibration import fit_intercept_delta

    factories = _real_model_factories()
    arrays = _final_training_arrays(inputs, combined, config)
    continuous_model = factories.fit_continuous(
        arrays["continuous_features"], arrays["target"], arrays["patient_ids"], config
    )
    baseline = factories.fit_tier(
        arrays["tier_features"], arrays["target"], arrays["patient_ids"], "baseline_sampler", config
    )
    selected = dict(baseline)
    tier_choice = combined["stable_selection"]["tier30"]
    if tier_choice["model_candidate"] == "episode_hard_negative_sampler":
        indices = arrays["tier30_episode_indices"]
        episode = factories.fit_tier(
            arrays["tier_features"][indices], arrays["target"][indices],
            arrays["patient_ids"][indices], "episode_hard_negative_sampler", config,
        )
        selected["tier30"] = episode["tier30"]
    continuous_choice = combined["stable_selection"]["continuous"]["name"]
    delta = 0.0
    if continuous_choice == "intercept_only":
        target = np.asarray(arrays["target"])
        prediction = np.asarray(combined.get("continuous_prediction"))
        if target.shape != prediction.shape or target.size == 0:
            raise ValueError("outer OOF target is required to freeze final delta")
        delta = fit_intercept_delta(target, prediction)
    combined["final_calibration"] = {"name": continuous_choice, "delta": float(delta)}
    return {
        "tier10_classifier.ubj": selected["tier10"],
        "tier30_classifier.ubj": selected["tier30"],
        "tier90_classifier.ubj": selected["tier90"],
        "direct_burden_regressor.ubj": continuous_model,
    }


def _write_diagnostics(output: Path, combined: dict, status: str, accepted: bool) -> None:
    _write_json(output / "nested_oof_selection.json", {"stable_selection": combined.get("stable_selection")})
    metrics = {
        "status": status,
        "accepted": accepted,
        "checks": combined.get("acceptance_checks", {}),
        "continuous": combined.get("continuous"),
        "tier10": combined.get("tier10"),
        "tier30": combined.get("tier30"),
        "tier90": combined.get("tier90"),
    }
    _write_json(output / "nested_oof_metrics.json", metrics)
    _write_csv(output / "per_fold_metrics.csv", combined.get("folds", []))
    _write_csv(output / "per_patient_metrics.csv", combined.get("per_patient_metrics", []))
    continuous_choice = (combined.get("stable_selection") or {}).get("continuous") or {}
    calibration = combined.get("final_calibration") or {
        "name": continuous_choice.get("name"), "delta": continuous_choice.get("delta", 0.0)
    }
    _write_json(output / "continuous_calibration.json", calibration)
    np.savez_compressed(
        output / "nested_oof_continuous_predictions.npz",
        source_indices=np.asarray(combined.get("source_indices", []), dtype=np.int64),
        outer_fold=np.asarray(combined.get("outer_fold", []), dtype=np.int64),
        patient_ids=np.asarray(combined.get("patient_ids", [])),
        record_ids=np.asarray(combined.get("record_ids", [])),
        starts_seconds=np.asarray(combined.get("starts_seconds", []), dtype=np.float64),
        continuous_prediction=np.asarray(combined.get("continuous_prediction", [])),
    )
    np.savez_compressed(
        output / "nested_oof_tier_probabilities.npz",
        source_indices=np.asarray(combined.get("source_indices", []), dtype=np.int64),
        outer_fold=np.asarray(combined.get("outer_fold", []), dtype=np.int64),
        patient_ids=np.asarray(combined.get("patient_ids", [])),
        record_ids=np.asarray(combined.get("record_ids", [])),
        starts_seconds=np.asarray(combined.get("starts_seconds", []), dtype=np.float64),
        tier10_probability=np.asarray(combined.get("tier10_probability", [])),
        tier30_probability=np.asarray(combined.get("tier30_probability", [])),
        tier90_probability=np.asarray(combined.get("tier90_probability", [])),
    )


def _discard_published_models(output: Path, names) -> None:
    for name in names:
        path = output / name
        if path.is_file():
            path.unlink()


def _cleanup_model_transaction(output: Path, names) -> None:
    _discard_published_models(output, names)
    staging = output / ".model-staging"
    if staging.is_dir():
        for path in staging.iterdir():
            if path.is_file():
                path.unlink()
        try:
            staging.rmdir()
        except OSError:
            pass


def _stop_monitor(monitor) -> None:
    if getattr(monitor, "_v16_stopped", False) or getattr(monitor, "_v16_stop_started", False):
        return
    monitor._v16_stop_started = True
    stop = getattr(monitor, "stop", None)
    try:
        if callable(stop):
            stop()
    finally:
        monitor._v16_stopped = True


def _stop_monitor_preserving(primary, monitor):
    """Stop resource monitoring without hiding a failure from the main run."""
    try:
        _stop_monitor(monitor)
    except BaseException as stop_error:
        raise stop_error from primary


def _raise_with_monitor_error(primary, monitor):
    monitor_error = None
    try:
        _stop_monitor(monitor)
    except BaseException as error:
        monitor_error = error
    if monitor_error is not None:
        raise ExceptionGroup("v16 run and monitor shutdown failed", [primary, monitor_error])
    raise primary


def _stop_monitor_or_raise(primary, monitor):
    if primary is None:
        _stop_monitor(monitor)
        return
    _raise_with_monitor_error(primary, monitor)


def run(args) -> int:
    validate_formal_configuration(
        args.random_state,
        args.output_dir,
        getattr(args, "_registered_formal_output_directory", None)
        or registered_formal_output_directory(),
    )
    output = validate_output_directory(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    monitor = NullResourceMonitor()
    input_paths = {
        "train_data": args.train_data,
        "train_durations": args.train_durations,
        "train_events_csv": args.train_events_csv,
    }
    expected_models = set(_MODEL_NAMES)
    try:
        monitor = require_resource_monitor()
        monitor.start()
    except RuntimeError as error:
        rejection = _minimal_rejection_manifest(
            args, "rejected_on_resource_monitor", str(error),
            runtime_seconds=time.monotonic() - started, monitor=monitor,
        )
        _atomic_write_json(output / "run_manifest.json", rejection)
        return 1
    available_inputs, input_errors = _available_fingerprints(input_paths)
    try:
        baseline = _approved_baseline(input_paths)
        _assert_approved_unchanged(baseline, input_paths, "parent input fingerprint validation")
    except ProtocolDriftError as error:
        try:
            _stop_monitor(monitor)
        except BaseException as stop_error:
            raise ExceptionGroup("v16 run and monitor shutdown failed", [error, stop_error])
        rejection = _minimal_rejection_manifest(
            args, "rejected_on_frozen_protocol_drift", str(error),
            runtime_seconds=time.monotonic() - started, monitor=monitor,
            input_fingerprints=locals().get("baseline", {}).get("inputs", available_inputs),
            input_errors=input_errors,
        )
        _atomic_write_json(output / "frozen_protocol.json", rejection)
        _atomic_write_json(output / "run_manifest.json", rejection)
        return 1
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
        try:
            _stop_monitor(monitor)
        except BaseException as stop_error:
            raise ExceptionGroup("v16 run and monitor shutdown failed", [error, stop_error])
        rejection = _minimal_rejection_manifest(
            args, "rejected_on_input_validation", f"{type(error).__name__}: {error}",
            runtime_seconds=time.monotonic() - started, monitor=monitor,
            input_fingerprints=available_inputs, input_errors=input_errors,
        )
        _atomic_write_json(output / "run_manifest.json", rejection)
        return 1
    from .optimized_pipeline.nested_oof_v16 import NestedV16Config

    config = NestedV16Config(
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        inference_chunk_rows=args.inference_chunk_rows,
    )
    try:
        monitor.sample("before_nested_oof")
        combined, prepared = _run_isolated_nested_oof(args, monitor)
        _assert_approved_unchanged(baseline, input_paths, "isolated nested OOF")
        _write_json(output / "patient_fold_manifest.json", prepared["manifest"])
        _cleanup_outer_fold_staging(output)
        monitor.sample("after_nested_oof")
    except BaseException as error:
        _cleanup_model_transaction(output, expected_models)
        cleanup_error = None
        monitor_error = None
        try:
            _cleanup_outer_fold_staging(output)
        except BaseException as value:
            cleanup_error = value
        try:
            _stop_monitor(monitor)
        except BaseException as value:
            monitor_error = value
        drift = isinstance(error, ProtocolDriftError)
        input_failure = isinstance(error, WorkerInputValidationError)
        rejection = _minimal_rejection_manifest(
            args,
            (
                "rejected_on_frozen_protocol_drift"
                if drift
                else (
                    "rejected_on_input_validation"
                    if input_failure
                    else "rejected_on_nested_train_oof_error"
                )
            ),
            (
                str(error)
                if drift
                else (
                    f"{error.error_type}: {error}"
                    if input_failure
                    else f"{type(error).__name__}: {error}"
                )
            ),
            runtime_seconds=time.monotonic() - started,
            monitor=monitor,
            input_fingerprints=baseline["inputs"],
        )
        if drift:
            _atomic_write_json(output / "frozen_protocol.json", rejection)
        _atomic_write_json(output / "run_manifest.json", rejection)
        secondary = [value for value in (cleanup_error, monitor_error) if value is not None]
        if secondary:
            raise ExceptionGroup(
                "v16 isolated run and cleanup failed", [error, *secondary]
            )
        return 1
    try:
        checks = combined.get("acceptance_checks", {})
    except BaseException as error:
        _cleanup_model_transaction(output, expected_models)
        _raise_with_monitor_error(error, monitor)
    accepted = bool(checks.get("all") is True and all(value is True for key, value in checks.items() if key != "all"))
    status = "accepted_on_nested_train_oof" if accepted else "rejected_on_nested_train_oof"
    try:
        _write_diagnostics(output, combined, status, accepted)
    except BaseException as error:
        _raise_with_monitor_error(error, monitor)
    expected = expected_models
    models_committed = False
    try:
        _assert_approved_unchanged(baseline, input_paths, "nested OOF")
        if accepted:
            monitor.sample("before_final_training")
            _assert_approved_unchanged(baseline, input_paths, "before final training")
            inputs = validate_train_inputs(args)
            if _manifest_token(inputs["fold_manifest"]) != prepared["manifest_token"]:
                raise ProtocolDriftError(
                    "final training manifest differs from isolated OOF manifest"
                )
            models = fit_final_models(combined, inputs, config)
            monitor.sample("after_final_training")
            _assert_approved_unchanged(baseline, input_paths, "final training")
            if set(models) != expected:
                raise ValueError("final model set is incomplete")
            staging = output / ".model-staging"
            try:
                staging.mkdir(exist_ok=False)
                for name, model in models.items():
                    model.save_model(staging / name)
                    monitor.sample(f"saved:{name}")
                _assert_approved_unchanged(baseline, input_paths, "model save")
                for name in sorted(expected):
                    (staging / name).replace(output / name)
                staging.rmdir()
            except ProtocolDriftError:
                raise
            except OSError as error:
                raise ModelPublicationError(f"model publication failed: {error}") from error
            _assert_approved_unchanged(baseline, input_paths, "model publication")
            _write_diagnostics(output, combined, status, accepted)
        _assert_approved_unchanged(baseline, input_paths, "before protocol write")
        _stop_monitor(monitor)
        try:
            protocol = _build_frozen_protocol(
                output, args, status, accepted, checks,
                runtime_seconds=time.monotonic() - started, monitor=monitor, combined=combined,
            )
        except (OSError, ValueError) as error:
            raise ProtocolDriftError(f"protocol fingerprint failed: {type(error).__name__}: {error}") from error
        _assert_approved_unchanged(baseline, input_paths, "protocol construction")
        try:
            _atomic_write_json(output / "frozen_protocol.json", protocol)
            persisted = json.loads((output / "frozen_protocol.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            raise ProtocolDriftError(f"protocol persistence failed: {type(error).__name__}: {error}") from error
        if not verify_frozen_protocol(persisted):
            raise ProtocolDriftError("frozen protocol failed post-write verification")
        try:
            _atomic_write_json(output / "run_manifest.json", protocol)
        except OSError as error:
            raise ProtocolDriftError(f"terminal manifest persistence failed: {type(error).__name__}: {error}") from error
        models_committed = accepted
    except ProtocolDriftError as error:
        try:
            _stop_monitor(monitor)
        except BaseException as stop_error:
            _cleanup_model_transaction(output, expected)
            raise ExceptionGroup("v16 run and monitor shutdown failed", [error, stop_error])
        _cleanup_model_transaction(output, expected)
        rejection = _minimal_rejection_manifest(
            args, "rejected_on_frozen_protocol_drift", str(error),
            runtime_seconds=time.monotonic() - started, monitor=monitor,
            input_fingerprints=baseline["inputs"],
        )
        _atomic_write_json(output / "frozen_protocol.json", rejection)
        _atomic_write_json(output / "run_manifest.json", rejection)
        return 1
    except ModelPublicationError as error:
        try:
            _stop_monitor(monitor)
        except BaseException as stop_error:
            _cleanup_model_transaction(output, expected)
            raise ExceptionGroup("v16 run and monitor shutdown failed", [error, stop_error])
        _cleanup_model_transaction(output, expected)
        rejection = _minimal_rejection_manifest(
            args, "rejected_on_model_publication", str(error),
            runtime_seconds=time.monotonic() - started, monitor=monitor,
            input_fingerprints=baseline["inputs"],
        )
        _atomic_write_json(output / "frozen_protocol.json", rejection)
        _atomic_write_json(output / "run_manifest.json", rejection)
        return 1
    except BaseException as error:
        _cleanup_model_transaction(output, expected)
        _raise_with_monitor_error(error, monitor)
    finally:
        if not models_committed:
            _cleanup_model_transaction(output, expected)
        _stop_monitor(monitor)
    return 0 if accepted else 1


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "__prepare_outer_folds__":
        return _run_prepare_worker_entry(
            _build_worker_parser(prepare=True).parse_args(arguments[1:])
        )
    if arguments and arguments[0] == "__run_outer_fold__":
        return _run_outer_fold_worker(
            _build_worker_parser(prepare=False).parse_args(arguments[1:])
        )
    return run(build_parser().parse_args(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
