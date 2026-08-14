"""Train an independent 460-D seizure model for cascade diagnosis."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.metrics import probability_metrics
    from .optimized_pipeline.modeling import create_xgboost_classifier, _positive_probability
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.metrics import probability_metrics
    from optimized_pipeline.modeling import create_xgboost_classifier, _positive_probability


def _fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(Path(path).resolve()), "size_bytes": Path(path).stat().st_size, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--negative-ratio", type=float, default=3.0)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if args.negative_ratio <= 0:
        raise ValueError("negative ratio must be positive")

    batch = WindowBatch.from_npz(args.data)
    if batch.features.shape[1] != 460:
        raise ValueError(f"expected 460-D data, got {batch.features.shape[1]}")
    with np.load(args.split_indices, allow_pickle=False) as split:
        train_indices = np.asarray(split["train"], dtype=int)
        validation_indices = np.asarray(split["validation"], dtype=int)
        test_indices = np.asarray(split["test"], dtype=int)

    train_positive = train_indices[batch.labels[train_indices] == 1]
    train_negative = train_indices[batch.labels[train_indices] == 0]
    target_negative_count = min(train_negative.size, max(1, int(round(train_positive.size * args.negative_ratio))))
    rng = np.random.default_rng(args.random_state + 460)
    selected_negative = rng.choice(train_negative, size=target_negative_count, replace=False)
    selected = np.concatenate([train_positive, selected_negative])
    rng.shuffle(selected)

    model = create_xgboost_classifier(batch.labels[selected], random_state=args.random_state)
    model.fit(batch.features[selected], batch.labels[selected])
    validation = batch.subset(validation_indices)
    test = batch.subset(test_indices)
    validation_raw = _positive_probability(model, validation.features)
    calibrator = PlattCalibrator().fit(validation_raw, validation.labels)
    validation_probability = calibrator.transform(validation_raw)
    test_probability = calibrator.transform(_positive_probability(model, test.features))

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_model(output / "confirmation_model.ubj")
    metadata = {
        "format_version": 1,
        "detector_type": "enhanced460_seizure_single_diagnostic",
        "feature_schema_id": batch.feature_schema_id,
        "feature_dim": int(batch.features.shape[1]),
        "random_state": args.random_state,
        "negative_ratio": args.negative_ratio,
        "training_rows": int(selected.size),
        "training_positive_rows": int(train_positive.size),
        "training_negative_rows": int(selected_negative.size),
        "positive_class_weight": float(model.get_params()["scale_pos_weight"]),
        "calibrator": calibrator.__dict__,
        "data_fingerprint": _fingerprint(args.data),
        "split_fingerprint": _fingerprint(args.split_indices),
        "validation_metrics": probability_metrics(validation.labels, validation_probability).to_dict(),
        "test_metrics": probability_metrics(test.labels, test_probability).to_dict(),
        "probability_quantiles": {
            "validation": np.quantile(validation_probability, [0.5, 0.9, 0.99, 0.999]).tolist(),
            "test": np.quantile(test_probability, [0.5, 0.9, 0.99, 0.999]).tolist(),
            "validation_positive": np.quantile(validation_probability[validation.labels == 1], [0.1, 0.5, 0.9]).tolist(),
            "test_positive": np.quantile(test_probability[test.labels == 1], [0.1, 0.5, 0.9]).tolist(),
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (output / "enhanced_single_training.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
