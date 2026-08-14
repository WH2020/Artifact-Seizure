"""Build temporal/spatial Ceribell features from a base WindowBatch NPZ."""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.enhanced_features import (
        ENHANCED_FEATURE_SCHEMA_ID,
        augment_ceribell_features,
    )
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.enhanced_features import (
        ENHANCED_FEATURE_SCHEMA_ID,
        augment_ceribell_features,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit-output", required=True)
    parser.add_argument("--temporal-windows", nargs="+", type=int, default=[2, 5])
    args = parser.parse_args()

    batch = WindowBatch.from_npz(args.input)
    if batch.feature_schema_id != "ceribell8_robust80_v1":
        raise ValueError("enhancement currently requires ceribell8_robust80_v1")
    features = augment_ceribell_features(
        batch.features,
        batch.patient_ids,
        batch.record_ids,
        batch.starts_seconds,
        args.temporal_windows,
    )
    enhanced = WindowBatch(
        features=features,
        labels=batch.labels,
        patient_ids=batch.patient_ids,
        record_ids=batch.record_ids,
        starts_seconds=batch.starts_seconds,
        window_seconds=batch.window_seconds,
        feature_schema_id=ENHANCED_FEATURE_SCHEMA_ID,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    enhanced.to_npz(output)
    audit = {
        "input_schema_id": batch.feature_schema_id,
        "output_schema_id": ENHANCED_FEATURE_SCHEMA_ID,
        "input_feature_dim": int(batch.features.shape[1]),
        "output_feature_dim": int(features.shape[1]),
        "temporal_windows_seconds": list(args.temporal_windows),
        "spatial_feature_dim": 60,
        "windows": int(batch.size),
        "patients": int(np.unique(batch.patient_ids).size),
        "records": int(
            sum(
                1
                for index in range(batch.size)
                if index == 0
                or batch.patient_ids[index] != batch.patient_ids[index - 1]
                or batch.record_ids[index] != batch.record_ids[index - 1]
            )
        ),
        "finite": bool(np.isfinite(features).all()),
    }
    audit_path = Path(args.audit_output)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
