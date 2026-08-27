"""Single-outer, resource-only ConvNeXt1D diagnostic on authenticated packed EEG.

This command performs forward/backward resource measurements without an optimizer
step.  It never emits clinical/event metrics, trains a model, or writes a
checkpoint.  All results are permanently non-promotable.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import heapq
import importlib
import json
import os
from pathlib import Path
import random
import threading
import time
from typing import Callable, Mapping
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


FROZEN_CANDIDATE_MANIFEST_SHA256 = (
    "dc99d3ae1fdf2c2955c2757f4b78f54cd30a2f5c37272fbbc5aa5ab96c2eb702"
)


class PackedDiagnosticError(RuntimeError):
    pass


@dataclass(frozen=True)
class PackedDiagnosticConfig:
    outer_fold: int = 2
    train_candidates: int = 8
    held_candidates: int = 8
    batch_size: int = 2
    seed: int = 42
    sample_rate_hz: int = 50
    history_seconds: int = 60
    local_seconds: tuple[int, int] = (2, 5)
    max_sampled_peak_rss_delta_bytes: int = 512 * 1024 * 1024
    max_parameters: int = 250_000
    max_activation_upper_bound_bytes: int = 256 * 1024 * 1024
    min_candidates_per_second: float = 1.0
    max_open_mmaps: int = 8

    def __post_init__(self) -> None:
        if not 0 <= self.outer_fold < 5:
            raise PackedDiagnosticError("outer_fold must be in 0..4")
        if min(self.train_candidates, self.held_candidates, self.batch_size) <= 0:
            raise PackedDiagnosticError("candidate and batch counts must be positive")
        if (
            self.max_sampled_peak_rss_delta_bytes <= 0
            or self.max_parameters <= 0
            or self.max_activation_upper_bound_bytes <= 0
            or self.min_candidates_per_second <= 0
            or self.max_open_mmaps <= 0
        ):
            raise PackedDiagnosticError("resource limits must be positive")
        if (
            self.sample_rate_hz != 50
            or self.history_seconds != 60
            or self.local_seconds != (2, 5)
        ):
            raise PackedDiagnosticError("resource diagnostic is frozen to 50 Hz, 60 s, 2/5 s")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise PackedDiagnosticError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _digest(value: object) -> str:
    if isinstance(value, str):
        result = value
    elif isinstance(value, Mapping):
        result = value.get("sha256")
    else:
        result = None
    if not isinstance(result, str) or len(result) != 64:
        raise PackedDiagnosticError("SHA-256 must be a 64-character string")
    try:
        int(result, 16)
    except ValueError as exc:
        raise PackedDiagnosticError("SHA-256 must be hexadecimal") from exc
    return result.lower()


def _json(path: Path) -> object:
    try:
        with path.open("rb") as handle:
            return json.load(handle)
    except (OSError, ValueError, TypeError) as exc:
        raise PackedDiagnosticError(f"invalid JSON {path}: {exc}") from exc


def _state(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return int(stat.st_size), int(stat.st_mtime_ns)


def _snapshot(paths: list[Path]) -> dict[str, dict[str, object]]:
    return {
        str(path.resolve()): {
            "bytes": _state(path)[0],
            "mtime_ns": _state(path)[1],
            "sha256": _sha(path),
        }
        for path in paths
    }


def _revalidate(snapshot: Mapping[str, Mapping[str, object]]) -> None:
    for name, expected in snapshot.items():
        path = Path(name)
        if _state(path) != (int(expected["bytes"]), int(expected["mtime_ns"])):
            raise PackedDiagnosticError(f"source drift: {path}")
        if _sha(path) != expected["sha256"]:
            raise PackedDiagnosticError(f"source drift: {path}")


def slice_causal_context(
    signal: np.ndarray, *, end_sample: int, history_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(signal)
    if values.ndim != 2 or values.shape[0] != 8 or values.dtype != np.float32:
        raise PackedDiagnosticError("packed signal must be float32 with shape (8,samples)")
    if not isinstance(end_sample, int) or not 0 < end_sample <= values.shape[1]:
        raise PackedDiagnosticError("candidate end_sample is outside its record")
    if history_samples <= 0:
        raise PackedDiagnosticError("history_samples must be positive")
    start = max(0, end_sample - history_samples)
    observed = values[:, start:end_sample]
    output = np.zeros((8, history_samples), dtype=np.float32)
    valid = np.zeros(history_samples, dtype=np.float32)
    output[:, -observed.shape[1] :] = observed
    valid[-observed.shape[1] :] = 1.0
    return output, valid


def deterministic_candidate_sample(
    source_rows: np.ndarray,
    record_codes: np.ndarray,
    packed_record_codes: set[int],
    *,
    limit: int,
    seed: int,
) -> np.ndarray:
    rows = np.asarray(source_rows, dtype=np.int64)
    records = np.asarray(record_codes, dtype=np.int64)
    if rows.ndim != 1 or records.shape != rows.shape or limit <= 0:
        raise PackedDiagnosticError("candidate sampling axes are invalid")
    heap: list[tuple[int, int]] = []
    for row, record in zip(rows, records):
        if int(record) not in packed_record_codes:
            continue
        token = hashlib.sha256(f"{seed}:{int(row)}".encode()).digest()
        priority = int.from_bytes(token[:8], "big")
        item = (-priority, -int(row))
        if len(heap) < limit:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return np.asarray(sorted(-row for _, row in heap), dtype="<i8")


class _Sampler:
    def __init__(self, probe: Callable[[], int] | None):
        self.probe = probe or self._default_probe
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self.error: Exception | None = None
        self.baseline = self._read(required=True)
        self._peak = self.baseline
        self.thread = threading.Thread(target=self._run, daemon=True)

    @property
    def peak(self) -> int:
        with self._lock:
            return self._peak

    @staticmethod
    def _default_probe() -> int:
        import psutil

        return int(psutil.Process().memory_info().rss)

    def _read(self, *, required: bool = False) -> int:
        try:
            return int(self.probe())
        except StopIteration:
            if required:
                raise PackedDiagnosticError("RSS probe has no baseline sample")
            return self.peak
        except Exception as exc:
            self.error = exc
            raise PackedDiagnosticError(f"RSS probe failed: {exc}") from exc

    def sample(self) -> int:
        value = self._read()
        with self._lock:
            self._peak = max(self._peak, value)
        return value

    def _run(self) -> None:
        while not self.stop_event.wait(0.01):
            try:
                self.sample()
            except Exception:
                return

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        if self.stop_event.is_set():
            return
        self.sample()
        self.stop_event.set()
        self.thread.join(timeout=1.0)
        if self.thread.is_alive():
            raise PackedDiagnosticError("RSS sampler thread did not stop")
        if self.error is not None:
            raise PackedDiagnosticError(f"RSS probe failed: {self.error}")


class _CandidateDataset(Dataset):
    def __init__(self, source, candidates, records, history_samples):
        self.source = source
        self.candidates = candidates
        self.records = records
        self.history_samples = history_samples

    def __len__(self):
        return len(self.candidates)

    def __getitem__(self, index):
        row = self.candidates[index]
        record = self.records[int(row["record_code"])]
        identity = (record["patient_id"], record["record_id"])
        end_sample = int(row["end_sample"])
        record_samples = int(self.source.record_samples(identity))
        if not 0 < end_sample <= record_samples:
            raise PackedDiagnosticError("candidate end_sample is outside its packed record")
        start_sample = max(0, end_sample - self.history_samples)
        observed = np.asarray(
            self.source.read_slice(identity, start_sample, end_sample), dtype=np.float32
        )
        if observed.shape != (8, end_sample - start_sample):
            raise PackedDiagnosticError("packed causal slice shape is invalid")
        context = np.zeros((8, self.history_samples), dtype=np.float32)
        valid = np.zeros(self.history_samples, dtype=np.float32)
        context[:, -observed.shape[1] :] = observed
        valid[-observed.shape[1] :] = 1.0
        mask = np.asarray(self.source.lead_masks[identity], dtype=np.float32)
        if mask.shape != (8,) or np.any((mask != 0) & (mask != 1)) or not np.any(mask):
            raise PackedDiagnosticError("packed lead mask is invalid")
        context[mask == 0] = 0.0
        return {
            "signal": torch.from_numpy(context),
            "valid_mask": torch.from_numpy(valid),
            "lead_mask": torch.from_numpy(mask),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
        }


def _official_core_module():
    """Import the core from either package mode or direct-script mode."""

    try:
        return importlib.import_module(
            "Seizure_Detection.optimized_pipeline.convnext1d_confirmation"
        )
    except ModuleNotFoundError as error:
        if error.name != "Seizure_Detection":
            raise
        return importlib.import_module(
            "optimized_pipeline.convnext1d_confirmation"
        )


def _official_loader(manifest_path: Path, **kwargs):
    module = _official_core_module()
    return module.load_packed_signal_source(manifest_path, **kwargs)


def _official_model():
    module = _official_core_module()
    # Keep the same architecture contract used by the formal branch.  The
    # resource dataset still supplies the frozen 60-second causal context.
    config = module.ConvNeXt1DConfig()
    return module.ConvNeXt1DConfirmation(config)


def _close_memmap(value: object) -> None:
    mmap = getattr(value, "_mmap", None)
    if mmap is not None and not getattr(mmap, "closed", False):
        mmap.close()


def _open_memmap_count(values: list[object]) -> int:
    return sum(
        1
        for value in values
        if getattr(value, "_mmap", None) is not None
        and not getattr(getattr(value, "_mmap"), "closed", False)
    )


def _default_rename_probe(path: Path) -> bool:
    moved = path.with_name(f"{path.name}.rename-probe-{uuid.uuid4().hex}")
    path.rename(moved)
    try:
        moved.rename(path)
    finally:
        if moved.exists() and not path.exists():
            moved.rename(path)
    return True


def _model_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


_RNG_LOCK = threading.Lock()


def _seed_runtime(seed: int) -> dict[str, object]:
    _RNG_LOCK.acquire()
    try:
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.random.get_rng_state().clone(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        }
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return state
    except BaseException:
        _RNG_LOCK.release()
        raise


def _restore_runtime(state: Mapping[str, object]) -> None:
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.random.set_rng_state(state["torch"])
        torch.use_deterministic_algorithms(
            bool(state["deterministic"]), warn_only=bool(state["warn_only"])
        )
        torch.backends.cudnn.deterministic = bool(state["cudnn_deterministic"])
        torch.backends.cudnn.benchmark = bool(state["cudnn_benchmark"])
    finally:
        _RNG_LOCK.release()


def _model_config(model: torch.nn.Module) -> dict[str, object]:
    config = getattr(model, "config", None)
    fields = (
        "channels", "sample_rate_hz", "history_seconds", "local_seconds",
        "width", "depths", "kernel_size", "expansion", "dropout",
    )
    if config is None or any(not hasattr(config, name) for name in fields):
        raise PackedDiagnosticError("model config evidence is incomplete")
    return {
        name: list(getattr(config, name))
        if name in {"local_seconds", "depths"}
        else getattr(config, name)
        for name in fields
    }


def _convnext_source_path() -> Path:
    origin = getattr(_official_core_module(), "__file__", None)
    if not isinstance(origin, str) or not origin:
        raise PackedDiagnosticError("official ConvNeXt source is unavailable")
    return Path(origin)


def run_packed_resource_diagnostic(
    candidate_plan_dir: str | os.PathLike[str],
    columnar_store_dir: str | os.PathLike[str],
    packed_manifest_path: str | os.PathLike[str],
    output_json: str | os.PathLike[str],
    *,
    expected_candidate_manifest_sha256: str = FROZEN_CANDIDATE_MANIFEST_SHA256,
    expected_packed_manifest_sha256: str,
    config: PackedDiagnosticConfig | None = None,
    packed_loader: Callable[..., object] | None = None,
    model_factory: Callable[[], torch.nn.Module] | None = None,
    rename_probe: Callable[[Path], bool] | None = None,
    rss_probe: Callable[[], int] | None = None,
    before_publish_hook: Callable[[], None] | None = None,
) -> dict[str, object]:
    cfg = config or PackedDiagnosticConfig()
    candidate_dir = Path(candidate_plan_dir)
    columnar_dir = Path(columnar_store_dir)
    packed_path = Path(packed_manifest_path)
    output = Path(output_json)
    if output.exists():
        raise PackedDiagnosticError("output already exists")
    candidate_path = candidate_dir / "candidate_plan_manifest_v1.json"
    if _sha(candidate_path) != _digest(expected_candidate_manifest_sha256):
        raise PackedDiagnosticError("candidate manifest SHA mismatch")
    if _sha(packed_path) != _digest(expected_packed_manifest_sha256):
        raise PackedDiagnosticError("packed manifest SHA mismatch")
    candidate = _json(candidate_path)
    schema_path = columnar_dir / "schema.json"
    schema = _json(schema_path)
    packed = _json(packed_path)
    if not all(isinstance(value, Mapping) for value in (candidate, schema, packed)):
        raise PackedDiagnosticError("source manifests must be objects")
    if (
        candidate.get("scope") != "non_promotable_constraint_diagnostic_v1"
        or candidate.get("promotable") is not False
        or candidate.get("format_id") != "tusz_xgb_candidate_plan_v1"
    ):
        raise PackedDiagnosticError("candidate plan scope/format mismatch")
    if (
        schema.get("scope") != "complete_official_train"
        or schema.get("promotable") is not True
        or schema.get("feature_dim") != 80
        or schema.get("window_seconds") != 1.0
    ):
        raise PackedDiagnosticError("columnar source is not complete official train")
    if (
        packed.get("schema_version") != "packed_signal_shards_v1"
        or packed.get("scope") != "non_promotable_diagnostic_packed_signals_v1"
        or packed.get("promotable") is not False
        or packed.get("sample_rate_hz") != 50
        or packed.get("channels") != 8
    ):
        raise PackedDiagnosticError("packed source scope/schema mismatch")
    rows = int(schema.get("rows", -1))
    if candidate.get("source_snapshot", {}).get("rows") != rows or rows <= 0:
        raise PackedDiagnosticError("candidate/columnar row universe mismatch")
    output_hashes = schema.get("output_sha256")
    source_files = candidate.get("source_snapshot", {}).get("files")
    required = (
        "records.jsonl", "labels.i8", "outer_fold.i8", "patient_code.u16",
        "record_code.u16", "starts.f64",
    )
    if not isinstance(output_hashes, Mapping) or not isinstance(source_files, Mapping):
        raise PackedDiagnosticError("columnar source bindings are missing")
    tracked = [candidate_path, schema_path, packed_path]
    for name in required:
        path = columnar_dir / name
        if (
            name not in output_hashes
            or _sha(path) != _digest(output_hashes[name])
            or name not in source_files
            or _digest(source_files[name]) != _digest(output_hashes[name])
        ):
            raise PackedDiagnosticError(f"columnar source binding mismatch: {name}")
        tracked.append(path)
    if "schema.json" not in source_files or _digest(source_files["schema.json"]) != _sha(schema_path):
        raise PackedDiagnosticError("candidate does not bind columnar schema")
    artifacts = candidate.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise PackedDiagnosticError("candidate artifact map is missing")
    for relative, expected in artifacts.items():
        path = candidate_dir / relative
        if _sha(path) != _digest(expected):
            raise PackedDiagnosticError(f"candidate artifact hash mismatch: {relative}")
        tracked.append(path)
    descriptor = packed.get("index_columns", {}).get("record_code")
    if not isinstance(descriptor, Mapping):
        raise PackedDiagnosticError("packed record_code index is missing")
    record_index_path = packed_path.parent / str(descriptor.get("path"))
    if _sha(record_index_path) != _digest(descriptor.get("sha256")):
        raise PackedDiagnosticError("packed record_code index hash mismatch")
    packed_codes_array = np.load(record_index_path, mmap_mode="r", allow_pickle=False)
    try:
        if packed_codes_array.dtype.str != "<u2" or packed_codes_array.ndim != 1:
            raise PackedDiagnosticError("packed record_code index dtype/shape mismatch")
        packed_codes = set(np.asarray(packed_codes_array, dtype=int).tolist())
    finally:
        _close_memmap(packed_codes_array)
    tracked.append(record_index_path)
    snapshot = _snapshot(list(dict.fromkeys(tracked)))

    records = [json.loads(line) for line in (columnar_dir / "records.jsonl").read_text("utf-8").splitlines()]
    if len(records) != int(schema.get("records", -1)):
        raise PackedDiagnosticError("columnar record count mismatch")
    auxiliary_memmaps: list[object] = []
    aux_open_mmap_peak = 0
    try:
        record_codes = np.memmap(
            columnar_dir / "record_code.u16", mode="r", dtype="<u2", shape=(rows,)
        )
        starts = np.memmap(
            columnar_dir / "starts.f64", mode="r", dtype="<f8", shape=(rows,)
        )
        labels = np.memmap(
            columnar_dir / "labels.i8", mode="r", dtype="i1", shape=(rows,)
        )
        auxiliary_memmaps.extend((record_codes, starts, labels))
        folds = candidate.get("outer_folds")
        if not isinstance(folds, list) or len(folds) != 5:
            raise PackedDiagnosticError("candidate plan must contain five outer folds")
        held_record_union: set[int] = set()
        for expected_outer, fold_entry in enumerate(folds):
            if not isinstance(fold_entry, Mapping) or (
                fold_entry.get("outer_fold") != expected_outer
                or fold_entry.get("path") != f"outer{expected_outer}"
            ):
                raise PackedDiagnosticError("candidate outer folds are not canonical")
            count = int(fold_entry.get("candidates", -1))
            if count < 0:
                raise PackedDiagnosticError("candidate held axis count is invalid")
            if count == 0:
                continue
            held_axis = np.memmap(
                candidate_dir / f"outer{expected_outer}"
                / "candidate_source_row_index.i64",
                mode="r",
                dtype="<i8",
                shape=(count,),
            )
            auxiliary_memmaps.append(held_axis)
            aux_open_mmap_peak = max(
                aux_open_mmap_peak, _open_memmap_count(auxiliary_memmaps)
            )
            try:
                for start in range(0, count, 65_536):
                    source_rows = np.asarray(
                        held_axis[start : min(count, start + 65_536)], dtype=np.int64
                    )
                    if np.any((source_rows < 0) | (source_rows >= rows)):
                        raise PackedDiagnosticError("candidate held axis is outside source rows")
                    held_record_union.update(
                        int(value) for value in record_codes[source_rows].tolist()
                    )
            finally:
                _close_memmap(held_axis)
        if held_record_union != packed_codes:
            raise PackedDiagnosticError(
                "packed records do not exactly match the all-outer held candidate union"
            )

        entry = folds[cfg.outer_fold]
        if entry.get("outer_fold") != cfg.outer_fold:
            raise PackedDiagnosticError("requested single outer does not match candidate plan")
        outer_dir = candidate_dir / entry["path"]
        oof_rows = np.memmap(
            outer_dir / "oof_source_row_index.i64", mode="r", dtype="<i8",
            shape=(int(entry["oof_rows"]),),
        )
        oof_scores = np.memmap(
            outer_dir / "oof_scores.f32", mode="r", dtype="<f4", shape=oof_rows.shape,
        )
        held_rows = np.memmap(
            outer_dir / "candidate_source_row_index.i64", mode="r", dtype="<i8",
            shape=(int(entry["candidates"]),),
        )
        auxiliary_memmaps.extend((oof_rows, oof_scores, held_rows))
        aux_open_mmap_peak = max(
            aux_open_mmap_peak, _open_memmap_count(auxiliary_memmaps)
        )
        selected_held_records = {
            int(value) for value in record_codes[np.asarray(held_rows, dtype=np.int64)].tolist()
        }
        if not selected_held_records <= packed_codes:
            raise PackedDiagnosticError("selected outer held candidate record is missing from packed")
        threshold = np.float32(entry["alarm_config"]["seizure_threshold"])
        selected_oof = np.asarray(oof_rows[oof_scores >= threshold], dtype="<i8")
        selected_oof_records = np.asarray(record_codes[selected_oof], dtype="<u2")
        train_rows = deterministic_candidate_sample(
            selected_oof, selected_oof_records, packed_codes,
            limit=cfg.train_candidates, seed=cfg.seed,
        )
        held_records = np.asarray(record_codes[held_rows], dtype="<u2")
        held_sample = deterministic_candidate_sample(
            held_rows, held_records, packed_codes,
            limit=cfg.held_candidates, seed=cfg.seed + 1,
        )
        if train_rows.size == 0 or held_sample.size == 0:
            raise PackedDiagnosticError("packed-covered train/held sample is empty")

        def candidate_rows(axis: np.ndarray) -> list[dict[str, int]]:
            result = []
            for source_row in axis:
                row = int(source_row)
                code = int(record_codes[row])
                end_float = (float(starts[row]) + 1.0) * 50.0
                end = int(round(end_float))
                if (
                    abs(end_float - end) > 1e-6
                    or not 0 < end
                    <= round(float(records[code]["duration_seconds"]) * 50)
                ):
                    raise PackedDiagnosticError("candidate end_sample is not record-bounded")
                result.append(
                    {
                        "source_row": row,
                        "record_code": code,
                        "end_sample": end,
                        "label": int(labels[row]),
                    }
                )
            return result

        train_candidates = candidate_rows(train_rows)
        held_candidates = candidate_rows(held_sample)
        incomplete_oof_universe = bool(
            set(selected_oof_records.astype(int).tolist()) - packed_codes
        )
        missing_oof_record_codes = sorted(
            set(selected_oof_records.astype(int).tolist()) - packed_codes
        )
    finally:
        for value in reversed(auxiliary_memmaps):
            _close_memmap(value)
    aux_open_after_close = _open_memmap_count(auxiliary_memmaps)
    if aux_open_after_close != 0:
        raise PackedDiagnosticError("auxiliary mmap retained after close")

    identities: list[tuple[str, str]] = []
    durations: dict[str, float] = {}
    for expected_code, record in enumerate(records):
        if int(record["record_code"]) != expected_code:
            raise PackedDiagnosticError("columnar records are not continuous record_code order")
        identity = (str(record["patient_id"]), str(record["record_id"]))
        identities.append(identity)
        if identity[1] in durations:
            raise PackedDiagnosticError("record_id is not unique in the full columnar universe")
        durations[identity[1]] = float(record["duration_seconds"])

    loader = packed_loader or _official_loader

    def authenticate_packed() -> object:
        return loader(
            packed_path,
            expected_manifest_sha256=expected_packed_manifest_sha256,
            record_identities=identities,
            record_durations_seconds=durations,
            expected_record_indices=packed_codes,
            max_open_mmaps=1,
            scope_mode="complete_official",
        )

    total_measured_started = time.perf_counter()
    sampler = _Sampler(rss_probe)
    sampler.start()
    source = None
    final_source = None
    hooks = []
    activation = {"current": 0, "upper": 0}
    initial_auth_seconds = 0.0
    final_auth_seconds = 0.0
    backend_open_mmap_peak = 0
    open_after_close = -1
    final_open_after_close = -1
    rng_state: dict[str, object] | None = None
    backward_seconds = 0.0
    try:
        sampler.sample()
        auth_started = time.perf_counter()
        source = authenticate_packed()
        initial_auth_seconds = time.perf_counter() - auth_started
        rng_state = _seed_runtime(cfg.seed)
        model = (model_factory or _official_model)()
        model_config_payload = _model_config(model)
        initial_model_hash = _model_hash(model)
        for module in model.modules():
            if module is model:
                continue

            def hook(_module, _inputs, output, activation=activation):
                tensors = output if isinstance(output, (tuple, list)) else (output,)
                used = sum(
                    int(value.numel() * value.element_size())
                    for value in tensors if isinstance(value, torch.Tensor)
                )
                activation["current"] += used
                activation["upper"] = max(activation["upper"], activation["current"])

            hooks.append(module.register_forward_hook(hook))
        history_samples = cfg.history_seconds * cfg.sample_rate_hz
        train_dataset = _CandidateDataset(source, train_candidates, records, history_samples)
        held_dataset = _CandidateDataset(source, held_candidates, records, history_samples)
        masked_leads = 0
        backend_open_mmap_peak = int(getattr(source, "open_mmap_count", 0))
        try:
            model.train()
            train_batch = next(
                iter(
                    DataLoader(
                        train_dataset,
                        batch_size=cfg.batch_size,
                        shuffle=False,
                        num_workers=0,
                    )
                )
            )
            masked_leads += int(torch.sum(train_batch["lead_mask"] == 0).item())
            activation["current"] = 0
            probabilities = model(
                train_batch["signal"], train_batch["lead_mask"], train_batch["valid_mask"]
            )
            # Resource-only backward: deliberately no optimizer and no parameter update.
            backward_started = time.perf_counter()
            torch.nn.functional.binary_cross_entropy(
                probabilities, train_batch["label"]
            ).backward()
            backward_seconds = time.perf_counter() - backward_started
            backend_open_mmap_peak = max(
                backend_open_mmap_peak, int(getattr(source, "open_mmap_count", 0))
            )
            model.eval()
            inference_started = time.perf_counter()
            inferred = 0
            with torch.no_grad():
                for batch in DataLoader(
                    held_dataset,
                    batch_size=cfg.batch_size,
                    shuffle=False,
                    num_workers=0,
                ):
                    masked_leads += int(torch.sum(batch["lead_mask"] == 0).item())
                    activation["current"] = 0
                    _ = model(batch["signal"], batch["lead_mask"], batch["valid_mask"])
                    inferred += int(batch["signal"].shape[0])
                    backend_open_mmap_peak = max(
                        backend_open_mmap_peak,
                        int(getattr(source, "open_mmap_count", 0)),
                    )
            inference_seconds = time.perf_counter() - inference_started
            final_model_hash = _model_hash(model)
            if final_model_hash != initial_model_hash:
                raise PackedDiagnosticError("resource backward step changed model parameters")
        finally:
            for handle in hooks:
                handle.remove()
            hooks.clear()
            source.close()
            open_after_close = int(getattr(source, "open_mmap_count", -1))
            source = None
        if open_after_close != 0:
            raise PackedDiagnosticError("packed source retained open mmap after close")

        _revalidate(snapshot)
        if before_publish_hook is not None:
            before_publish_hook()
        if output.exists():
            raise PackedDiagnosticError("concurrent publisher created output; refusing replacement")
        shard_path = packed_path.parent / packed["shards"][0]["path"]
        rename_passed = bool((rename_probe or _default_rename_probe)(shard_path))
        if not rename_passed:
            raise PackedDiagnosticError("Windows rename probe failed")
        _revalidate(snapshot)
        sampler.sample()
        final_auth_started = time.perf_counter()
        final_source = authenticate_packed()
        final_auth_seconds = time.perf_counter() - final_auth_started
        sampler.sample()
        backend_open_mmap_peak = max(
            backend_open_mmap_peak,
            int(getattr(final_source, "open_mmap_count", 0)),
            int(getattr(final_source, "max_open_mmap_count", 0)),
        )
        final_source.close()
        final_open_after_close = int(getattr(final_source, "open_mmap_count", -1))
        final_source = None
        if final_open_after_close != 0:
            raise PackedDiagnosticError("final packed authentication retained open mmap")
        _revalidate(snapshot)
        sampler.stop()
    finally:
        try:
            for handle in hooks:
                handle.remove()
            if source is not None:
                source.close()
            if final_source is not None:
                final_source.close()
        finally:
            try:
                if rng_state is not None:
                    _restore_runtime(rng_state)
            finally:
                sampler.stop()

    rss_delta = max(0, sampler.peak - sampler.baseline)
    total_measured_seconds = time.perf_counter() - total_measured_started
    parameters = sum(parameter.numel() for parameter in model.parameters())
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    candidates_per_second = inferred / max(inference_seconds, 1e-9)
    total_open_mmap_peak = max(aux_open_mmap_peak, backend_open_mmap_peak)
    if parameters > cfg.max_parameters:
        raise PackedDiagnosticError(
            f"parameters resource gate exceeded: {parameters} > {cfg.max_parameters}"
        )
    if activation["upper"] > cfg.max_activation_upper_bound_bytes:
        raise PackedDiagnosticError(
            "activation resource gate exceeded: "
            f"{activation['upper']} > {cfg.max_activation_upper_bound_bytes}"
        )
    if rss_delta > cfg.max_sampled_peak_rss_delta_bytes:
        raise PackedDiagnosticError(
            f"RSS resource gate exceeded: {rss_delta} > {cfg.max_sampled_peak_rss_delta_bytes}"
        )
    if candidates_per_second < cfg.min_candidates_per_second:
        raise PackedDiagnosticError(
            "throughput resource gate failed: "
            f"{candidates_per_second} < {cfg.min_candidates_per_second}"
        )
    if total_open_mmap_peak > cfg.max_open_mmaps:
        raise PackedDiagnosticError(
            f"open mmap resource gate exceeded: {total_open_mmap_peak} > {cfg.max_open_mmaps}"
        )
    result = {
        "schema_version": "convnext1d_packed_resource_diagnostic_v1",
        "scope": "non_promotable_packed_resource_diagnostic_v1",
        "promotable": False,
        "acceptance_conclusion": "controlled_reject",
        "purpose": "resource_only_backward_no_optimizer_no_checkpoint",
        "clinical_metrics_emitted": False,
        "checkpoint_written": False,
        "outer_fold": cfg.outer_fold,
        "incomplete_oof_universe": incomplete_oof_universe,
        "candidate_universe_audit": {
            "all_outer_held_record_count": len(held_record_union),
            "packed_record_count": len(packed_codes),
            "selected_outer_held_record_count": len(selected_held_records),
            "missing_selected_oof_record_count": len(missing_oof_record_codes),
            "missing_selected_oof_record_codes": missing_oof_record_codes,
            "held_union_exact": True,
        },
        "candidate_samples": {
            "nested_oof_available": int(train_rows.size),
            "held_available": int(held_sample.size),
            "deterministic_seed": cfg.seed,
        },
        "causal_context": {
            "sample_rate_hz": 50,
            "history_seconds": 60,
            "local_seconds": [2, 5],
            "future_samples_read": 0,
        },
        "source_authentication": {
            "candidate_manifest_sha256": expected_candidate_manifest_sha256,
            "packed_manifest_sha256": expected_packed_manifest_sha256,
            "columnar_schema_sha256": _sha(schema_path),
            "initial_packed_auth_seconds": initial_auth_seconds,
            "final_packed_auth_seconds": final_auth_seconds,
        },
        "model": {
            "model_config": model_config_payload,
            "initial_model_sha256": initial_model_hash,
            "final_model_sha256": final_model_hash,
            "parameters_unchanged": final_model_hash == initial_model_hash,
        },
        "code_provenance": {
            "benchmark_script_sha256": _sha(Path(__file__).resolve()),
            "convnext1d_source_sha256": _sha(_convnext_source_path()),
            "torch_version": str(torch.__version__),
        },
        "timing": {
            "backward_seconds": backward_seconds,
            "total_measured_seconds": total_measured_seconds,
        },
        "resource": {
            "parameters": int(parameters),
            "parameter_bytes": int(parameter_bytes),
            "activation_upper_bound_bytes": int(activation["upper"]),
            "rss_start_bytes": int(sampler.baseline),
            "sampled_peak_rss_bytes": int(sampler.peak),
            "sampled_peak_rss_delta_bytes": int(rss_delta),
            "max_sampled_peak_rss_delta_bytes": cfg.max_sampled_peak_rss_delta_bytes,
            "max_parameters": cfg.max_parameters,
            "max_activation_upper_bound_bytes": cfg.max_activation_upper_bound_bytes,
            "min_candidates_per_second": cfg.min_candidates_per_second,
            "max_open_mmaps": cfg.max_open_mmaps,
            "measurement": "psutil_sampled_process_rss_10ms_initial_auth_slice_backward_inference_final_auth_rename_probe",
            "passed": True,
        },
        "held_inference": {
            "candidates": inferred,
            "seconds": inference_seconds,
            "candidates_per_second": candidates_per_second,
        },
        "lead_mask_audit": {"masked_leads": masked_leads},
        "packed_backend": {
            "max_open_mmaps": total_open_mmap_peak,
            "aux_open_mmaps_peak": aux_open_mmap_peak,
            "backend_open_mmaps_peak": backend_open_mmap_peak,
            "aux_open_mmaps_after_close": aux_open_after_close,
            "open_mmaps_after_close": max(
                aux_open_after_close, open_after_close, final_open_after_close
            ),
            "windows_rename_probe_passed": rename_passed,
        },
    }
    if output.exists():
        raise PackedDiagnosticError("concurrent publisher created output; refusing replacement")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f"{output.name}.building-{uuid.uuid4().hex}")
    raw = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    try:
        with staging.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        if output.exists():
            raise PackedDiagnosticError(
                "concurrent publisher created output; refusing replacement"
            )
        os.rename(staging, output)
    except PackedDiagnosticError:
        staging.unlink(missing_ok=True)
        raise
    except OSError as exc:
        staging.unlink(missing_ok=True)
        raise PackedDiagnosticError(f"output publication failed: {exc}") from exc
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run non-promotable packed EEG resource diagnostic")
    parser.add_argument("--candidate-plan", type=Path, required=True)
    parser.add_argument("--columnar-store", type=Path, required=True)
    parser.add_argument("--packed-manifest", type=Path, required=True)
    parser.add_argument("--expected-packed-manifest-sha256", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, choices=range(5), default=2)
    parser.add_argument("--train-candidates", type=int, default=8)
    parser.add_argument("--held-candidates", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_packed_resource_diagnostic(
        args.candidate_plan,
        args.columnar_store,
        args.packed_manifest,
        args.output_json,
        expected_packed_manifest_sha256=args.expected_packed_manifest_sha256,
        config=PackedDiagnosticConfig(
            outer_fold=args.outer_fold,
            train_candidates=args.train_candidates,
            held_candidates=args.held_candidates,
            batch_size=args.batch_size,
        ),
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
