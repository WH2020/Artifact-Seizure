"""Train an event-balanced 460-D confirmation model.

This is an experimental branch. It uses the frozen patient split, validation
calibration, and no test-derived selection. Positive windows are retained, but
their sample weights are normalized so each contiguous training seizure event
contributes the same total positive weight regardless of duration.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

try:
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.metrics import probability_metrics
    from .optimized_pipeline.modeling import _positive_probability, create_xgboost_classifier
except ImportError:
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import probability_metrics
    from optimized_pipeline.modeling import _positive_probability, create_xgboost_classifier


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


def _event_groups(batch, indices):
    """Return contiguous positive-window groups in chronological record order."""
    indices = np.sort(np.asarray(indices, dtype=int))
    positive = indices[batch.labels[indices] == 1]
    if positive.size == 0:
        return []
    groups = []
    start = 0
    for position in range(1, positive.size):
        previous = positive[position - 1]
        current = positive[position]
        same_stream = (
            batch.patient_ids[previous] == batch.patient_ids[current]
            and batch.record_ids[previous] == batch.record_ids[current]
        )
        contiguous = float(batch.starts_seconds[current] - batch.starts_seconds[previous]) <= (
            float(batch.window_seconds) + 1e-6
        )
        if not (same_stream and contiguous):
            groups.append(positive[start:position])
            start = position
    groups.append(positive[start:])
    return groups


def _positive_event_weights(batch, train_indices):
    groups = _event_groups(batch, train_indices)
    positive_indices = np.concatenate(groups) if groups else np.empty(0, dtype=int)
    weights = np.zeros(batch.size, dtype=np.float64)
    if not groups:
        return positive_indices, weights, []
    total_positive_rows = positive_indices.size
    event_total_weight = total_positive_rows / len(groups)
    lengths = []
    for group in groups:
        weights[group] = event_total_weight / group.size
        lengths.append(int(group.size))
    return positive_indices, weights, lengths


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--negative-ratio", type=float, default=3.0)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.negative_ratio <= 0:
        raise ValueError("negative ratio must be positive")
    batch = WindowBatch.from_npz(args.data)
    if batch.features.shape[1] != 460:
        raise ValueError(f"expected 460-D data, got {batch.features.shape[1]}")
    with np.load(args.split_indices, allow_pickle=False) as split:
        train_indices = np.asarray(split["train"], dtype=int)
        validation_indices = np.asarray(split["validation"], dtype=int)
        test_indices = np.asarray(split["test"], dtype=int)
    all_indices = np.concatenate([train_indices, validation_indices, test_indices])
    if np.unique(all_indices).size != batch.size or all_indices.size != batch.size:
        raise ValueError("split indices must be a disjoint partition of the data")

    train_positive, event_weights, event_lengths = _positive_event_weights(batch, train_indices)
    train_negative = train_indices[batch.labels[train_indices] == 0]
    target_negative_count = min(
        train_negative.size,
        max(1, int(round(train_positive.size * args.negative_ratio))),
    )
    rng = np.random.default_rng(args.random_state + 4600)
    selected_negative = rng.choice(train_negative, size=target_negative_count, replace=False)
    selected = np.concatenate([train_positive, selected_negative])
    rng.shuffle(selected)
    sample_weight = np.ones(selected.size, dtype=np.float64)
    positive_mask = batch.labels[selected] == 1
    sample_weight[positive_mask] = event_weights[selected[positive_mask]]
    positive_rows = int(positive_mask.sum())
    negative_rows = int((~positive_mask).sum())
    model = create_xgboost_classifier(
        batch.labels[selected],
        random_state=args.random_state,
        scale_pos_weight=negative_rows / max(positive_rows, 1),
    )
    model.fit(
        batch.features[selected],
        batch.labels[selected],
        sample_weight=sample_weight,
    )

    validation = batch.subset(validation_indices)
    validation_raw = _positive_probability(model, validation.features)
    calibrator = PlattCalibrator().fit(validation_raw, validation.labels)
    validation_probability = calibrator.transform(validation_raw)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_model(output / "confirmation_model.ubj")
    np.savez_compressed(
        output / "event_balanced_split_indices.npz",
        train=train_indices,
        validation=validation_indices,
        test=test_indices,
    )
    metadata = {
        "format_version": 1,
        "detector_type": "enhanced460_event_balanced_confirmation_diagnostic",
        "feature_schema_id": batch.feature_schema_id,
        "feature_dim": int(batch.features.shape[1]),
        "random_state": args.random_state,
        "negative_ratio": args.negative_ratio,
        "positive_weighting": "equal_total_weight_per_contiguous_train_event",
        "training_rows": int(selected.size),
        "training_positive_rows": positive_rows,
        "training_negative_rows": negative_rows,
        "training_event_count": len(event_lengths),
        "training_event_length_quantiles_windows": np.quantile(
            event_lengths, [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
        "training_positive_weight_sum": float(sample_weight[positive_mask].sum()),
        "training_negative_weight_sum": float(sample_weight[~positive_mask].sum()),
        "positive_class_weight": float(model.get_params()["scale_pos_weight"]),
        "calibrator": calibrator.__dict__,
        "data_fingerprint": _fingerprint(args.data),
        "split_fingerprint": _fingerprint(args.split_indices),
        "validation_metrics": probability_metrics(
            validation.labels, validation_probability
        ).to_dict(),
        "validation_probability_quantiles": {
            "all": np.quantile(validation_probability, [0.5, 0.9, 0.99, 0.999]).tolist(),
            "positive": np.quantile(
                validation_probability[validation.labels == 1], [0.1, 0.5, 0.9]
            ).tolist(),
            "negative": np.quantile(
                validation_probability[validation.labels == 0], [0.5, 0.9, 0.99, 0.999]
            ).tolist(),
        },
        "test_policy": "test indices retained only for downstream frozen-config diagnostic evaluation; no test tuning",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (output / "enhanced_single_training.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
