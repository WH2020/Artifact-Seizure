"""Synthetic parameter, RSS and throughput gate for the causal CNN Transformer."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

import psutil
import torch
from torch.nn import functional as F

from optimized_pipeline.convnext1d_transformer_end_to_end import (
    CausalConvNeXtTransformer1DEndToEnd,
    ConvNeXtTransformer1DConfig,
    MAX_TRAINABLE_PARAMETERS,
)


PREFERRED_RSS_DELTA_LIMIT_BYTES = 480 * 1024 * 1024
MANDATORY_RSS_DELTA_LIMIT_BYTES = 512 * 1024 * 1024
DEFAULT_OUTPUT = Path(
    "output/convnext1d_transformer/resource_smoke_v1_seed43.json"
)


class _PeakRSSMonitor:
    def __init__(self, interval_seconds: float = 0.01) -> None:
        self.process = psutil.Process(os.getpid())
        self.interval_seconds = float(interval_seconds)
        self.baseline = int(self.process.memory_info().rss)
        self.peak = self.baseline
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self.peak = max(self.peak, int(self.process.memory_info().rss))

    def __enter__(self) -> "_PeakRSSMonitor":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, int(self.process.memory_info().rss))

    @property
    def delta(self) -> int:
        return max(0, self.peak - self.baseline)


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def run_synthetic_resource_benchmark(
    *,
    config: ConvNeXtTransformer1DConfig | None = None,
    inference_batch_size: int = 10,
    training_batch_size: int = 8,
    inference_iterations: int = 5,
    torch_threads: int = 4,
    seed: int = 43,
) -> Mapping[str, object]:
    """Measure a real forward/backward step without reading any EEG corpus."""

    inference_batch_size = _positive_integer(
        inference_batch_size, "inference_batch_size"
    )
    training_batch_size = _positive_integer(
        training_batch_size, "training_batch_size"
    )
    inference_iterations = _positive_integer(
        inference_iterations, "inference_iterations"
    )
    torch_threads = _positive_integer(torch_threads, "torch_threads")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    config = ConvNeXtTransformer1DConfig() if config is None else config
    if not isinstance(config, ConvNeXtTransformer1DConfig):
        raise TypeError("config must be ConvNeXtTransformer1DConfig")

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(torch_threads)
    torch.manual_seed(seed)
    try:
        with _PeakRSSMonitor() as monitor:
            model = CausalConvNeXtTransformer1DEndToEnd(config)
            parameter_count = model.parameter_count
            if parameter_count > MAX_TRAINABLE_PARAMETERS:
                raise RuntimeError("model exceeds the frozen parameter gate")
            inference_signal = torch.randn(
                inference_batch_size,
                config.channels,
                config.history_samples,
                dtype=torch.float32,
            )
            inference_leads = torch.ones(
                inference_batch_size, config.channels, dtype=torch.float32
            )
            inference_valid = torch.ones(
                inference_batch_size, config.history_samples, dtype=torch.float32
            )
            model.eval()
            with torch.no_grad():
                warmup = model(
                    inference_signal, inference_leads, inference_valid
                )
                started = time.perf_counter()
                for _ in range(inference_iterations):
                    inference_output = model(
                        inference_signal, inference_leads, inference_valid
                    )
                inference_elapsed = time.perf_counter() - started
            if not bool(torch.isfinite(warmup).all()) or not bool(
                torch.isfinite(inference_output).all()
            ):
                raise RuntimeError("inference smoke produced nonfinite output")

            torch.manual_seed(seed + 1)
            training_signal = torch.randn(
                training_batch_size,
                config.channels,
                config.history_samples,
                dtype=torch.float32,
            )
            training_leads = torch.ones(
                training_batch_size, config.channels, dtype=torch.float32
            )
            training_valid = torch.ones(
                training_batch_size, config.history_samples, dtype=torch.float32
            )
            targets = torch.arange(training_batch_size, dtype=torch.float32) % 2
            learning_rate = 3e-4
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=learning_rate, weight_decay=1e-2
            )
            model.train()
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(training_signal, training_leads, training_valid)
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            optimizer.step()
            training_elapsed = time.perf_counter() - started
            loss_value = float(loss.detach().to("cpu"))
            if not math.isfinite(loss_value):
                raise RuntimeError("training smoke produced a nonfinite loss")
        rss_delta = monitor.delta
    finally:
        torch.set_num_threads(previous_threads)

    decisions = inference_batch_size * inference_iterations
    metadata = dict(
        model.resource_metadata(
            batch_size=max(inference_batch_size, training_batch_size)
        )
    )
    return {
        "schema_version": "cnn_transformer_resource_benchmark_v1",
        "scope": "synthetic_no_dataset_access",
        "promotable": False,
        "model_family": "causal_cnn_tiny_transformer",
        "candidate_policy": "none_full_timeline_dense_scan",
        "xgboost_role": "baseline_only_not_model_input_or_gate",
        "tcn_comparison_status": "not_accessed_parallel_boundary",
        "seed": int(seed),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "torch_threads": int(torch_threads),
        },
        "config": asdict(config),
        "parameter_count": int(parameter_count),
        "parameter_bytes": int(parameter_count * 4),
        "resource_metadata": metadata,
        "inference": {
            "batch_size": int(inference_batch_size),
            "iterations": int(inference_iterations),
            "elapsed_seconds": float(inference_elapsed),
            "decisions": int(decisions),
            "decisions_per_second": float(decisions / inference_elapsed),
            "realtime_multiple": float(decisions / inference_elapsed),
        },
        "training": {
            "batch_size": int(training_batch_size),
            "optimizer": "AdamW",
            "learning_rate": float(learning_rate),
            "optimizer_steps": 1,
            "elapsed_seconds": float(training_elapsed),
            "loss": loss_value,
        },
        "resource": {
            "baseline_rss_bytes": int(monitor.baseline),
            "sampled_peak_rss_bytes": int(monitor.peak),
            "sampled_peak_rss_delta_bytes": int(rss_delta),
            "preferred_limit_bytes": PREFERRED_RSS_DELTA_LIMIT_BYTES,
            "mandatory_limit_bytes": MANDATORY_RSS_DELTA_LIMIT_BYTES,
            "preferred_passed": bool(
                rss_delta <= PREFERRED_RSS_DELTA_LIMIT_BYTES
            ),
            "mandatory_passed": bool(
                rss_delta < MANDATORY_RSS_DELTA_LIMIT_BYTES
            ),
        },
    }
def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--inference-batch-size", type=int, default=10)
    parser.add_argument("--training-batch-size", type=int, default=8)
    parser.add_argument("--inference-iterations", type=int, default=5)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=43)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_synthetic_resource_benchmark(
        inference_batch_size=args.inference_batch_size,
        training_batch_size=args.training_batch_size,
        inference_iterations=args.inference_iterations,
        torch_threads=args.torch_threads,
        seed=args.seed,
    )
    _write_json_atomic(args.output, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
