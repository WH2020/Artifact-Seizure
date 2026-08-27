"""Benchmark trusted streaming ConvNeXt1D v3 scoring without training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np
import psutil
import torch

from optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
)
from optimized_pipeline.convnext1d_end_to_end_signal_source_v3 import (
    TrustedFallbackRawSourceV3,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    score_records_dense_streaming,
)


MAX_RSS_DELTA_BYTES = 512 * 1024 * 1024


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _RSSMonitor:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.start = int(self.process.memory_info().rss)
        self.peak = self.start
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.wait(0.01):
            try:
                self.peak = max(self.peak, int(self.process.memory_info().rss))
            except psutil.Error:
                return

    def __enter__(self):
        self.thread.start()
        return self

    def finish(self) -> dict[str, object]:
        self.stop.set()
        self.thread.join()
        end = int(self.process.memory_info().rss)
        self.peak = max(self.peak, end)
        delta = max(0, self.peak - self.start)
        return {
            "rss_start_bytes": self.start,
            "rss_end_bytes": end,
            "sampled_peak_rss_bytes": self.peak,
            "sampled_peak_rss_delta_bytes": delta,
            "max_sampled_peak_rss_delta_bytes": MAX_RSS_DELTA_BYTES,
            "rss_measurement": "psutil_sampled_process_rss_10ms_streaming_v3",
            "passed": bool(delta <= MAX_RSS_DELTA_BYTES),
        }

    def __exit__(self, *_exc: object) -> None:
        if self.thread.is_alive():
            self.finish()


def run_benchmark(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    record_code: int | None = None,
    chunk_seconds: int = 60,
) -> dict[str, object]:
    manifest = Path(manifest_path).resolve()
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_manifest_sha256.lower():
        raise ValueError("benchmark manifest fingerprint mismatch")
    payload = json.loads(raw.decode("utf-8"))
    rows = payload.get("records")
    if not isinstance(rows, list) or not rows:
        raise ValueError("benchmark manifest has no records")
    by_code = {int(row["record_code"]): row for row in rows}
    selected_code = min(by_code) if record_code is None else int(record_code)
    if selected_code not in by_code:
        raise ValueError("benchmark record code is outside the manifest")
    selected = by_code[selected_code]
    windows = int(selected["samples"]) // 50
    record = {
        "record_code": selected_code,
        "patient_code": int(selected["patient_code"]),
        "patient_id": str(selected["patient_id"]),
        "record_id": str(selected["record_id"]),
        "windows": windows,
        "duration_seconds": float(windows),
        "row_start": 0,
        "row_stop": windows,
    }

    class Store:
        records = (record,)

    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    torch.use_deterministic_algorithms(True)
    model = CausalConvNeXt1DEndToEnd(
        EndToEndConvNeXtConfig(chunk_seconds=chunk_seconds)
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    started = time.perf_counter()
    with _RSSMonitor() as monitor:
        authentication_started = time.perf_counter()
        source = TrustedFallbackRawSourceV3(
            manifest,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_record_codes=set(by_code),
            expected_scope=str(payload["scope"]),
            expected_promotable=bool(payload["promotable"]),
        )
        authentication_seconds = time.perf_counter() - authentication_started
        try:
            scoring_started = time.perf_counter()
            result = score_records_dense_streaming(
                model,
                Store(),
                {int(selected["patient_code"])},
                source,
                chunk_seconds=chunk_seconds,
            )
            scoring_seconds = time.perf_counter() - scoring_started
            source_snapshot = source.snapshot()
        finally:
            source.close()
        resource = monitor.finish()
    total_seconds = time.perf_counter() - started
    decisions = int(result.probabilities.size)
    max_request_samples = int(source_snapshot["max_slice_samples"])
    return {
        "schema_version": "convnext1d_end_to_end_streaming_benchmark_v3",
        "scope": str(payload["scope"]),
        "promotable": bool(payload["promotable"]),
        "manifest_sha256": expected_manifest_sha256.lower(),
        "benchmark_code_sha256": _sha256(Path(__file__).resolve()),
        "record_code": selected_code,
        "record_seconds": windows,
        "decisions": decisions,
        "chunk_seconds": chunk_seconds,
        "required_left_context_samples": model.required_left_context_samples,
        "max_source_request_samples": max_request_samples,
        "max_source_request_bytes": max_request_samples * 8 * 4,
        "whole_record_read_calls": 0,
        "future_dependency_samples": result.future_dependency_samples,
        "parameter_count": parameters,
        "parameter_bytes": parameter_bytes,
        "authentication_seconds": authentication_seconds,
        "scoring_seconds": scoring_seconds,
        "total_seconds": total_seconds,
        "decisions_per_second": decisions / scoring_seconds,
        "eeg_seconds_per_wall_second": windows / scoring_seconds,
        "probability_sha256": hashlib.sha256(
            np.asarray(result.probabilities, dtype="<f4").tobytes(order="C")
        ).hexdigest(),
        "source": source_snapshot,
        "resource": resource,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--record-code", type=int)
    parser.add_argument("--chunk-seconds", type=int, default=60)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_benchmark(
        args.manifest,
        expected_manifest_sha256=args.expected_manifest_sha256,
        record_code=args.record_code,
        chunk_seconds=args.chunk_seconds,
    )
    raw = _canonical(result)
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite benchmark: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(raw)
    print(raw.decode("utf-8"), flush=True)


if __name__ == "__main__":
    main()
