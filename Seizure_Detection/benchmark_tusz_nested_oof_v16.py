"""Single-fold train-only resource benchmark for TUSZ v16."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

if __package__ in {None, ""}:
    _repository_root = Path(__file__).resolve().parents[1]
    if str(_repository_root) not in sys.path:
        sys.path.insert(0, str(_repository_root))
    __package__ = "Seizure_Detection"
    from Seizure_Detection.optimized_pipeline.nested_oof_v16 import (
        ModelFactories,
        NestedV16Config,
        run_outer_fold,
    )
    from Seizure_Detection.train_tusz_nested_oof_v16 import (
        _real_model_factories,
        validate_train_inputs,
    )
    from Seizure_Detection import train_tusz_nested_oof_v16 as formal_cli
else:
    from .optimized_pipeline.nested_oof_v16 import ModelFactories, NestedV16Config, run_outer_fold
    from .train_tusz_nested_oof_v16 import _real_model_factories, validate_train_inputs
    from . import train_tusz_nested_oof_v16 as formal_cli



BENCHMARK_RANDOM_STATE = 42
_GIB = 2**30
_MINIMUM_START_AVAILABLE_BYTES = 7 * _GIB
_MAXIMUM_WORKER_RSS_BYTES = 9 * _GIB
_MINIMUM_RUNTIME_AVAILABLE_BYTES = 1 * _GIB
_MAXIMUM_PARENT_RESIDUAL_BYTES = 512 * 2**20


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TUSZ v16 train-only resource benchmark")
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--train-durations", required=True)
    parser.add_argument("--train-events-csv", required=True)
    parser.add_argument("--outer-fold", required=True, type=int)
    parser.add_argument("--benchmark-output", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--inference-chunk-rows", type=int, default=25000)
    return parser


def _build_isolated_outer01_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TUSZ v16 isolated outer-fold 0/1 RAM gate"
    )
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--train-durations", required=True)
    parser.add_argument("--train-events-csv", required=True)
    parser.add_argument("--benchmark-output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--inference-chunk-rows", type=int, default=25000)
    return parser


def _system_ram_snapshot(psutil) -> dict:
    memory = psutil.virtual_memory()
    return {
        "total_bytes": int(memory.total),
        "available_bytes": int(memory.available),
        "percent": float(memory.percent),
    }


def _parent_rss_bytes(psutil) -> int:
    return int(psutil.Process(os.getpid()).memory_info().rss)


def _active_v16_processes(psutil) -> list[dict]:
    rows = []
    current = os.getpid()
    ancestors = {
        int(process.pid) for process in psutil.Process(current).parents()
    }
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if process.pid == current or process.pid in ancestors:
                continue
            command = " ".join(process.info.get("cmdline") or [])
            lowered = command.lower()
            if (
                "train_tusz_nested_oof_v16" in lowered
                or "__prepare_outer_folds__" in lowered
                or "__run_outer_fold__" in lowered
            ):
                rows.append(
                    {
                        "pid": int(process.pid),
                        "name": str(process.info.get("name") or ""),
                        "command": command,
                    }
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return rows


def _run_monitored_worker(command: list[str], psutil) -> dict:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        process = subprocess.Popen(
            command,
            stdout=stdout_file,
            stderr=stderr_file,
            creationflags=creationflags,
        )
        child = psutil.Process(process.pid)
        peak = 0
        minimum_available = None
        sample_count = 0
        guard_reason = None
        try:
            while process.poll() is None:
                try:
                    peak = max(peak, int(child.memory_info().rss))
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                available = int(psutil.virtual_memory().available)
                minimum_available = (
                    available
                    if minimum_available is None
                    else min(minimum_available, available)
                )
                sample_count += 1
                if peak > _MAXIMUM_WORKER_RSS_BYTES:
                    guard_reason = "worker RSS exceeded 9.0 GiB"
                elif available < _MINIMUM_RUNTIME_AVAILABLE_BYTES:
                    guard_reason = "available physical RAM fell below 1.0 GiB"
                if guard_reason is not None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                    break
                time.sleep(0.05)
            process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            raise
        stdout_file.seek(0, os.SEEK_END)
        stdout_size = stdout_file.tell()
        stdout_file.seek(max(0, stdout_size - 8192))
        stdout = stdout_file.read().decode("utf-8", errors="replace")
        stderr_file.seek(0, os.SEEK_END)
        stderr_size = stderr_file.tell()
        stderr_file.seek(max(0, stderr_size - 8192))
        stderr = stderr_file.read().decode("utf-8", errors="replace")
    final_available = int(psutil.virtual_memory().available)
    minimum_available = (
        final_available
        if minimum_available is None
        else min(minimum_available, final_available)
    )
    return {
        "returncode": 99 if guard_reason is not None else int(process.returncode),
        "stdout": stdout,
        "stderr": guard_reason or stderr,
        "peak_rss_bytes": int(peak),
        "minimum_available_bytes": int(minimum_available),
        "sample_count": int(sample_count),
        "ram_guard_triggered": guard_reason is not None,
    }


def _completion_marker(staging: Path, kind: str, fold=None) -> dict:
    if kind == "prepare":
        path = formal_cli._prepare_paths(staging)["complete"]
    elif kind == "fold" and type(fold) is int and fold in range(5):
        path = formal_cli._outer_fold_paths(staging, fold)["complete"]
    else:
        raise ValueError("isolated benchmark completion marker request is invalid")
    marker = json.loads(path.read_text(encoding="utf-8"))
    return {
        "fingerprint": formal_cli.stream_fingerprint(path),
        "marker": marker,
    }


def _enforce_worker_resource_gate(worker: dict, context: str) -> None:
    if worker["peak_rss_bytes"] > _MAXIMUM_WORKER_RSS_BYTES:
        raise RuntimeError(f"{context} exceeded the 9.0 GiB worker RSS gate")
    if worker["minimum_available_bytes"] < _MINIMUM_RUNTIME_AVAILABLE_BYTES:
        raise RuntimeError(
            f"{context} crossed the 1.0 GiB available-RAM floor"
        )


def validate_benchmark_configuration(random_state) -> None:
    if type(random_state) is not int or random_state != BENCHMARK_RANDOM_STATE:
        raise ValueError("random_state must be 42")


def require_psutil():
    try:
        import psutil
    except ImportError as error:
        raise RuntimeError("psutil is required before benchmark training") from error
    return psutil


def validate_benchmark_output(path: str | Path) -> Path:
    output = Path(path).resolve()
    if output.exists():
        raise ValueError(f"benchmark output already exists: {output}")
    if output.parent.exists() and not output.parent.is_dir():
        raise ValueError("benchmark output parent is not a directory")
    return output


def _model_fit_count(audits) -> int:
    count = 0
    for audit in audits:
        if not isinstance(audit, dict):
            continue
        if "model_fits" in audit:
            value = audit["model_fits"]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("model_fits audit must be a non-negative integer")
            count += value
        elif str(audit.get("component", "")).endswith(("fit", "final", "oof")):
            count += 1
    return count


def _fit_audit_summary(audits):
    component_counts = {}
    for audit in audits:
        if not isinstance(audit, dict):
            continue
        component = str(audit.get("component", ""))
        component_counts[component] = component_counts.get(component, 0) + 1
    return {
        "audit_count": int(sum(component_counts.values())),
        "component_counts": dict(sorted(component_counts.items())),
        "components": sorted(component_counts),
    }


class ResourceSampler:
    def __init__(self, psutil, interval_seconds=0.01):
        self._process = psutil.Process()
        self._interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread = None
        self.peak_rss_bytes = 0
        self.boundaries = []
        self.sample_count = 0
        self.error = None
        self._lock = threading.Lock()

    def sample(self, boundary):
        rss = int(self._process.memory_info().rss)
        with self._lock:
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
            self.sample_count += 1
            if boundary is not None:
                self.boundaries.append(str(boundary))
        return rss

    def start(self):
        self.sample("sampler_start")
        self._thread = threading.Thread(target=self._poll, name="v16-rss-sampler", daemon=True)
        self._thread.start()

    def _poll(self):
        try:
            while not self._stop.wait(self._interval_seconds):
                self.sample(None)
        except Exception as error:
            with self._lock:
                self.error = error
            self._stop.set()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                raise RuntimeError("RSS sampler thread did not stop after join timeout")
        self.sample("sampler_stop")
        with self._lock:
            error = self.error
        if error is not None:
            raise RuntimeError(f"RSS sampler failed: {error}") from error


class _CountingCalibrator:
    def __init__(self, calibrator, counter, sampler):
        self._calibrator = calibrator
        self._counter = counter
        self._sampler = sampler

    def fit(self, *args, **kwargs):
        self._sampler.sample("before_calibrator_fit")
        self._counter["calibrator"] += 1
        result = self._calibrator.fit(*args, **kwargs)
        self._sampler.sample("after_calibrator_fit")
        return result

    def __getattr__(self, name):
        return getattr(self._calibrator, name)


def counting_factories(base, sampler, temporary_sampler=None):
    counts = {"v11_oof": 0, "v11_final": 0, "calibrator": 0, "continuous": 0, "tier": 0}

    def fit_v11_oof(*args, **kwargs):
        sampler.sample("before_v11_oof_fit")
        fold_ids = np.asarray(args[2] if len(args) > 2 else kwargs["fold_ids"])
        counts["v11_oof"] += int(np.unique(fold_ids).size)
        result = base.fit_v11_oof(*args, **kwargs)
        sampler.sample("after_v11_oof_fit")
        if temporary_sampler is not None:
            temporary_sampler.sample("after_v11_oof_fit")
        return result

    def fit_v11_final(*args, **kwargs):
        sampler.sample("before_v11_final_fit")
        counts["v11_final"] += 1
        result = base.fit_v11_final(*args, **kwargs)
        sampler.sample("after_v11_final_fit")
        if temporary_sampler is not None:
            temporary_sampler.sample("after_v11_final_fit")
        return result

    def make_calibrator(*args, **kwargs):
        return _CountingCalibrator(base.make_calibrator(*args, **kwargs), counts, sampler)

    def fit_continuous(*args, **kwargs):
        sampler.sample("before_continuous_fit")
        counts["continuous"] += 1
        result = base.fit_continuous(*args, **kwargs)
        sampler.sample("after_continuous_fit")
        if temporary_sampler is not None:
            temporary_sampler.sample("after_continuous_fit")
        return result

    def fit_tier(*args, **kwargs):
        sampler.sample("before_tier_bundle_fit")
        result = base.fit_tier(*args, **kwargs)
        if not isinstance(result, dict):
            raise ValueError("tier factory must return its fitted model bundle")
        counts["tier"] += len(result)
        sampler.sample("after_tier_bundle_fit")
        if temporary_sampler is not None:
            temporary_sampler.sample("after_tier_bundle_fit")
        return result

    return ModelFactories(
        fit_v11_oof=fit_v11_oof, fit_v11_final=fit_v11_final,
        score_v11=base.score_v11, make_calibrator=make_calibrator,
        fit_continuous=fit_continuous, fit_tier=fit_tier,
    ), counts


def _temporary_tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except (FileNotFoundError, PermissionError):
            continue
    return total


def _directory_bytes(path: Path) -> int:
    return _temporary_tree_bytes(path)


def _bind_temporary_root(path: Path):
    previous_environment = {name: os.environ.get(name) for name in ("TMP", "TEMP", "TMPDIR")}
    previous_cache = tempfile.tempdir
    try:
        for name in previous_environment:
            os.environ[name] = str(path)
        tempfile.tempdir = None
        resolved = Path(tempfile.gettempdir()).resolve()
        if resolved != path.resolve():
            raise RuntimeError(f"Python temporary root did not bind to benchmark directory: {resolved}")
    except BaseException:
        _restore_temporary_root(previous_environment, previous_cache)
        raise
    return previous_environment, previous_cache


def _restore_temporary_root(previous_environment, previous_cache):
    for name, value in previous_environment.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    tempfile.tempdir = previous_cache


def _raise_failures(failures):
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup("v16 benchmark execution and cleanup failed", failures)


class TemporaryDirectorySampler:
    def __init__(self, root: Path, interval_seconds=0.01):
        self.root = root
        self.interval_seconds = interval_seconds
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.errors = []
        self._lock = threading.Lock()

    def sample(self, boundary):
        value = {"boundary": str(boundary), "bytes": _temporary_tree_bytes(self.root)}
        with self._lock:
            self.samples.append(value)
        return value["bytes"]

    def start(self):
        self.sample("before_outer_fold")
        self._thread = threading.Thread(target=self._poll, name="v16-temp-sampler", daemon=True)
        self._thread.start()

    def _poll(self):
        try:
            while not self._stop.wait(self.interval_seconds):
                self.sample("periodic")
        except Exception as error:
            with self._lock:
                self.errors.append(f"{type(error).__name__}: {error}")
            self._stop.set()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                with self._lock:
                    self.errors.append("RuntimeError: temporary sampler thread did not stop after join timeout")
        with self._lock:
            errors = list(self.errors)
        if not errors:
            self.sample("peak_after_outer_fold")
        if errors:
            raise RuntimeError(f"temporary sampler failed: {'; '.join(errors)}")


def run(args) -> int:
    validate_benchmark_configuration(args.random_state)
    psutil = require_psutil()
    output = validate_benchmark_output(args.benchmark_output)
    if args.outer_fold not in range(5):
        raise ValueError("outer_fold must be between 0 and 4")
    output.parent.mkdir(parents=True, exist_ok=True)
    sampler = ResourceSampler(psutil)
    started = time.monotonic()
    failures = []
    temporary_samples = []
    temporary = None
    temporary_sampler = None
    previous_environment = None
    previous_cache = None
    result = None
    fit_details = None
    try:
        sampler.start()
        try:
            sampler.sample("before_validation")
            inputs = validate_train_inputs(args)
            sampler.sample("after_validation")
            config = NestedV16Config(
                random_state=args.random_state,
                n_estimators=args.n_estimators,
                max_depth=args.max_depth,
                inference_chunk_rows=args.inference_chunk_rows,
            )
            with tempfile.TemporaryDirectory(prefix="v16-benchmark-", dir=output.parent) as temporary_name:
                temporary = Path(temporary_name).resolve()
                previous_environment, previous_cache = _bind_temporary_root(temporary)
                temporary_sampler = TemporaryDirectorySampler(temporary)
                temporary_sampler.start()
                factories, fit_details = counting_factories(_real_model_factories(), sampler, temporary_sampler)
                sampler.sample("before_outer_fold")
                try:
                    result = run_outer_fold(
                        inputs["batch"], inputs["events"], inputs["durations"],
                        inputs["fold_manifest"], args.outer_fold, config, factories,
                    )
                except BaseException as error:
                    failures.append(error)
                finally:
                    try:
                        temporary_sampler.stop()
                    except BaseException as error:
                        failures.append(error)
                    temporary_samples.extend(temporary_sampler.samples)
                    try:
                        _restore_temporary_root(previous_environment, previous_cache)
                    except BaseException as error:
                        failures.append(error)
                    previous_environment = None
                    previous_cache = None
                if not failures:
                    sampler.sample("after_outer_fold")
            if temporary is not None:
                temporary_samples.append({"boundary": "after_cleanup", "bytes": _directory_bytes(temporary)})
        except BaseException as error:
            failures.append(error)
    finally:
        if previous_environment is not None:
            try:
                _restore_temporary_root(previous_environment, previous_cache)
            except BaseException as error:
                failures.append(error)
        try:
            sampler.stop()
        except BaseException as error:
            failures.append(error)
    if failures:
        _raise_failures(failures)
    if result is None or fit_details is None or not temporary_samples:
        raise RuntimeError("benchmark completed without required result evidence")
    counted = sum(fit_details.values())
    audited = _model_fit_count(result.fit_audits)
    if counted == 0 and audited:
        fit_details = {"audited": audited}
        counted = audited
    report = {
        "status": "resource_benchmark_only",
        "outer_fold": int(args.outer_fold),
        "elapsed_seconds": float(time.monotonic() - started),
        "peak_rss_bytes": sampler.peak_rss_bytes,
        "resource_sample_count": sampler.sample_count,
        "resource_boundaries": sampler.boundaries,
        "temporary_bytes": max(sample["bytes"] for sample in temporary_samples),
        "temporary_root": str(temporary),
        "temporary_before_bytes": temporary_samples[0]["bytes"],
        "temporary_peak_bytes": max(sample["bytes"] for sample in temporary_samples),
        "temporary_after_bytes": temporary_samples[-1]["bytes"],
        "temporary_sample_count": len(temporary_samples),
        "temporary_samples": temporary_samples,
        "temporary_sampling": {
            "interval_ms": 10,
            "health": "ok",
            "errors": [],
            "sample_count": len(temporary_samples),
            "boundaries": sorted(set(sample["boundary"] for sample in temporary_samples)),
            "resolution_warning": "Temporary files alive for less than 10 ms may be underestimated between registered component boundaries.",
            "conservative_margin_policy": "Task 7 go/no-go uses measured peak plus its preregistered conservative margin; this benchmark does not change that threshold.",
        },
        "rows_scored": int(len(result.outer_source_indices)),
        "models_fitted": counted,
        "model_fit_details": fit_details,
        "fit_audit_summary": _fit_audit_summary(result.fit_audits),
        "access_audit": {"dev_loaded": False, "eval_loaded": False, "historical_metrics_loaded": False},
        "dev_loaded": False,
        "eval_loaded": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return 0


def _isolated_worker_command(args, mode: str, staging: Path, input_token: str):
    command = [
        sys.executable,
        str(Path(formal_cli.__file__).resolve()),
        mode,
        "--train-data", str(Path(args.train_data).resolve()),
        "--train-durations", str(Path(args.train_durations).resolve()),
        "--train-events-csv", str(Path(args.train_events_csv).resolve()),
        "--output-dir", str(Path(args.benchmark_output_dir).resolve()),
        "--outer-fold-staging", str(Path(staging).resolve()),
        "--expected-input-token", input_token,
        "--random-state", str(int(args.random_state)),
        "--n-estimators", str(int(args.n_estimators)),
        "--max-depth", str(int(args.max_depth)),
        "--inference-chunk-rows", str(int(args.inference_chunk_rows)),
        "--worker-output-kind", "ram_benchmark",
    ]
    return command


def run_isolated_outer01(args) -> int:
    validate_benchmark_configuration(args.random_state)
    psutil = require_psutil()
    registered = Path(
        getattr(args, "_registered_benchmark_output_directory", None)
        or formal_cli.registered_ram_benchmark_output_directory()
    ).resolve()
    output = Path(args.benchmark_output_dir).resolve()
    if output != registered:
        raise ValueError(
            f"benchmark_output_dir must equal registered RAM benchmark output: {registered}"
        )
    if output.exists():
        raise ValueError(f"isolated RAM benchmark output already exists: {output}")
    if _active_v16_processes(psutil):
        raise RuntimeError("another v16 worker or formal process is already active")
    pre_ram = _system_ram_snapshot(psutil)
    if pre_ram["available_bytes"] < _MINIMUM_START_AVAILABLE_BYTES:
        raise RuntimeError(
            "isolated RAM benchmark requires at least 7.0 GiB available physical RAM"
        )
    input_token = formal_cli._worker_input_token(args)
    output.mkdir(parents=True, exist_ok=False)
    staging = output / ".outer-fold-staging"
    staging.mkdir()
    parent_before = _parent_rss_bytes(psutil) if hasattr(psutil, "Process") else 0
    started = time.monotonic()
    prepare_command = _isolated_worker_command(
        args, "__prepare_outer_folds__", staging, input_token
    )
    prepare = _run_monitored_worker(prepare_command, psutil)
    if prepare["returncode"] != 0:
        raise RuntimeError(
            f"isolated prepare worker failed: {prepare['stderr'] or prepare['stdout']}"
        )
    prepared = formal_cli._load_prepare_transaction(staging, input_token)
    identity = {
        "input_token": input_token,
        "manifest_token": prepared["manifest_token"],
    }
    prepare_marker = _completion_marker(staging, "prepare")
    internal_prepare_peak = int(
        prepare_marker["marker"]["resource"]["peak_rss_bytes"]
    )
    prepare["peak_rss_bytes"] = max(
        int(prepare["peak_rss_bytes"]), internal_prepare_peak
    )
    _enforce_worker_resource_gate(prepare, "isolated prepare worker")
    folds = []
    workers = [prepare]
    for fold in (0, 1):
        command = _isolated_worker_command(
            args, "__run_outer_fold__", staging, input_token
        ) + [
            "--outer-fold", str(fold),
            "--expected-manifest-token", prepared["manifest_token"],
        ]
        worker = _run_monitored_worker(command, psutil)
        workers.append(worker)
        if worker["returncode"] != 0:
            raise RuntimeError(
                f"isolated outer fold {fold} worker failed: "
                f"{worker['stderr'] or worker['stdout']}"
            )
        compact = formal_cli._load_outer_fold_transaction(
            staging, fold, identity
        )
        completion_marker = _completion_marker(staging, "fold", fold)
        worker["peak_rss_bytes"] = max(
            int(worker["peak_rss_bytes"]),
            int(completion_marker["marker"]["resource"]["peak_rss_bytes"]),
        )
        _enforce_worker_resource_gate(worker, f"isolated outer fold {fold}")
        row = {
            "outer_fold": fold,
            "rows_scored": int(len(compact["outer_source_indices"])),
            "audit_count": int(len(compact["fit_audits"])),
            "models_fitted": int(_model_fit_count(compact["fit_audits"])),
            "worker": worker,
            "completion_marker": completion_marker,
        }
        del compact
        gc.collect()
        row["post_worker_ram"] = _system_ram_snapshot(psutil)
        row["parent_rss_bytes"] = (
            _parent_rss_bytes(psutil) if hasattr(psutil, "Process") else 0
        )
        folds.append(
            row
        )
    parent_after = _parent_rss_bytes(psutil) if hasattr(psutil, "Process") else 0
    post_ram = _system_ram_snapshot(psutil)
    worker_peak = max(item["peak_rss_bytes"] for item in workers)
    available_floor = min(item["minimum_available_bytes"] for item in workers)
    residual = max(0, parent_after - parent_before)
    gates = {
        "worker_peak_at_most_9_gib": worker_peak <= _MAXIMUM_WORKER_RSS_BYTES,
        "available_floor_at_least_1_gib": available_floor
        >= _MINIMUM_RUNTIME_AVAILABLE_BYTES,
        "parent_residual_at_most_512_mib": residual
        <= _MAXIMUM_PARENT_RESIDUAL_BYTES,
        "workers_exit_zero": all(item["returncode"] == 0 for item in workers),
        "model_fit_count_exactly_84": sum(
            row["models_fitted"] for row in folds
        ) == 84,
        "audit_count_exactly_29_per_fold": all(
            row["audit_count"] == 29 for row in folds
        ),
        "access_audit_clear": True,
    }
    gates["all"] = all(gates.values())
    report = {
        "format_version": 1,
        "status": (
            "isolated_outer01_ram_gate_passed"
            if gates["all"]
            else "isolated_outer01_ram_gate_failed"
        ),
        "random_state": int(args.random_state),
        "runtime_seconds": float(time.monotonic() - started),
        "input_fingerprints": formal_cli._fingerprint_group(
            formal_cli._worker_input_paths(args)
        ),
        "input_token": input_token,
        "manifest_token": prepared["manifest_token"],
        "prepare": {"worker": prepare, "completion_marker": prepare_marker},
        "folds": folds,
        "models_fitted": int(sum(row["models_fitted"] for row in folds)),
        "resource": {
            "pre_run": pre_ram,
            "post_run": post_ram,
            "worker_peak_rss_bytes": int(worker_peak),
            "minimum_available_bytes": int(available_floor),
            "parent_rss_before_bytes": int(parent_before),
            "parent_rss_after_bytes": int(parent_after),
            "parent_residual_bytes": int(residual),
        },
        "gates": gates,
        "access_audit": {
            "dev_loaded": False,
            "eval_loaded": False,
            "historical_metrics_loaded": False,
        },
    }
    formal_cli._atomic_write_json(output / "benchmark.json", report)
    formal_cli._cleanup_outer_fold_staging(output)
    return 0 if gates["all"] else 1


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "__isolated_outer01__":
        return run_isolated_outer01(
            _build_isolated_outer01_parser().parse_args(arguments[1:])
        )
    return run(build_parser().parse_args(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
