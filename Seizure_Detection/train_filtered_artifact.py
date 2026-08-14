"""Train a TUAR artifact classifier after removing TUEP-overlapping patients."""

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
    from .optimized_pipeline.splitting import grouped_train_validation_test_split
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.metrics import probability_metrics
    from optimized_pipeline.modeling import create_xgboost_classifier, _positive_probability
    from optimized_pipeline.splitting import grouped_train_validation_test_split


def _fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(Path(path).resolve()), "size_bytes": Path(path).stat().st_size, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    batch = WindowBatch.from_npz(args.data)
    split = grouped_train_validation_test_split(
        batch.patient_ids, labels=batch.labels, random_state=args.random_state
    )
    model = create_xgboost_classifier(batch.labels[split.train], random_state=args.random_state)
    model.fit(batch.features[split.train], batch.labels[split.train])
    validation = batch.subset(split.validation)
    test = batch.subset(split.test)
    calibrator = PlattCalibrator().fit(
        _positive_probability(model, validation.features), validation.labels
    )
    validation_probability = calibrator.transform(_positive_probability(model, validation.features))
    test_probability = calibrator.transform(_positive_probability(model, test.features))

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_model(output / "artifact_model.ubj")
    np.savez_compressed(output / "artifact_split_indices.npz", train=split.train, validation=split.validation, test=split.test)
    metadata = {
        "format_version": 1,
        "detector_type": "tuar_artifact_only_filtered_overlap",
        "feature_schema_id": batch.feature_schema_id,
        "feature_dim": int(batch.features.shape[1]),
        "random_state": args.random_state,
        "positive_class_weight": float(model.get_params()["scale_pos_weight"]),
        "calibrator": calibrator.__dict__,
        "excluded_overlap_patients": json.loads(Path(args.audit).read_text(encoding="utf-8"))["excluded_overlap_patients"],
        "data_fingerprint": _fingerprint(args.data),
        "audit_fingerprint": _fingerprint(args.audit),
        "split_patients": {
            name: sorted(np.unique(batch.patient_ids[getattr(split, name)]).tolist())
            for name in ("train", "validation", "test")
        },
        "split_rows": {name: int(getattr(split, name).size) for name in ("train", "validation", "test")},
        "dataset_counts": {
            "windows": int(batch.size), "positive_windows": int(batch.labels.sum()),
            "patients": int(np.unique(batch.patient_ids).size), "records": int(np.unique(batch.record_ids).size),
        },
        "validation_metrics": probability_metrics(validation.labels, validation_probability).to_dict(),
        "test_metrics": probability_metrics(test.labels, test_probability).to_dict(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (output / "artifact_training.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
