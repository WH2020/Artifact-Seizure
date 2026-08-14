"""Private-module, source-bound runner for the v15 fine-search experiment."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import uuid


ORIGINAL_SOURCE_DEPENDENCIES = (
    "optimized_pipeline/burden.py",
    "optimized_pipeline/calibration.py",
    "optimized_pipeline/contracts.py",
    "train_tusz_burden_head.py",
    "train_tusz_direct_burden_regression.py",
    "train_tusz_official_baseline.py",
    "train_tusz_sequential_confirmation.py",
    "train_tusz_tiered_burden_heads.py",
    "train_tusz_tiered_burden_persistence.py",
)
EXTRA_SOURCE_DEPENDENCIES = (
    "optimized_pipeline/enhanced_features.py",
    "optimized_pipeline/modeling.py",
    "optimized_pipeline/postprocessing.py",
    "train_tusz_tiered_burden_fine_search_frozen_v2.py",
)
BOUND_SOURCE_DEPENDENCIES = (
    ORIGINAL_SOURCE_DEPENDENCIES + EXTRA_SOURCE_DEPENDENCIES
)
_FINGERPRINT_CHUNK_BYTES = 4 * 1024 * 1024


def _fingerprint(path):
    resolved = Path(path).resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        while True:
            chunk = stream.read(_FINGERPRINT_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _upstream_freeze_token_matches(protocol):
    expected = protocol.get("freeze_token")
    if not expected:
        return False
    values = dict(protocol)
    values.pop("freeze_token")
    serializations = (
        json.dumps(values, sort_keys=True),
        json.dumps(values, sort_keys=True, separators=(",", ":")),
    )
    return any(
        hashlib.sha256(serialized.encode("utf-8")).hexdigest() == expected
        for serialized in serializations
    )


def _verify_upstream_protocol(path):
    protocol_path = Path(path).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not _upstream_freeze_token_matches(protocol):
        raise ValueError(f"upstream freeze token does not match: {protocol_path}")
    expected_items = [protocol["source"]]
    for group_name in (
        "train_input_fingerprints",
        "source_dependencies",
        "frozen_artifacts",
    ):
        expected_items.extend(protocol.get(group_name, {}).values())
    for expected in expected_items:
        actual = _fingerprint(expected["path"])
        if actual["sha256"] != expected["sha256"]:
            raise ValueError(f"upstream fingerprint changed: {expected['path']}")
    return protocol


def _bind_validation_hooks(implementation):
    original_load_v13_oof = implementation._load_v13_oof
    original_validate_v13_lineage = implementation._validate_v13_lineage

    def load_v13_oof_with_exact_protocol(v13_root):
        expected_protocol_path = (
            Path(v13_root).resolve() / "frozen_protocol.json"
        )
        expected_protocol = _verify_upstream_protocol(expected_protocol_path)
        result = original_load_v13_oof(v13_root)
        returned_protocol_path = Path(result[1]).resolve()
        if returned_protocol_path != expected_protocol_path:
            raise ValueError(
                "v13 protocol path mismatch: "
                f"expected {expected_protocol_path}, got {returned_protocol_path}"
            )
        if result[0] != expected_protocol:
            raise ValueError("v13 protocol payload mismatch during load")
        return result

    def validate_v13_lineage_with_exact_upstreams(
        v13_protocol, v13_oof, train_oof_path, v11_root, v12_root
    ):
        _verify_upstream_protocol(
            Path(v11_root).resolve() / "frozen_protocol.json"
        )
        _verify_upstream_protocol(
            Path(v12_root).resolve() / "frozen_protocol.json"
        )
        return original_validate_v13_lineage(
            v13_protocol,
            v13_oof,
            train_oof_path,
            v11_root,
            v12_root,
        )

    implementation._load_v13_oof = load_v13_oof_with_exact_protocol
    implementation._validate_v13_lineage = (
        validate_v13_lineage_with_exact_upstreams
    )
    return implementation


def _new_private_implementation():
    source_path = Path(__file__).resolve().with_name(
        "train_tusz_tiered_burden_fine_search.py"
    )
    module_name = f"_tusz_v15_frozen_v2_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load private v15 implementation: {source_path}")
    implementation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    implementation.SOURCE_DEPENDENCIES = BOUND_SOURCE_DEPENDENCIES
    return _bind_validation_hooks(implementation)


def main():
    implementation = _new_private_implementation()
    return implementation.main()


if __name__ == "__main__":
    main()
