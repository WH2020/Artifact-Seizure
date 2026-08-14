"""Source-bound compatibility runner for the v15 fine-search experiment.

The original v15 entry point is retained as an immutable baseline. This runner
adds the transitive runtime modules used by full-timeline scoring to the freeze
manifest and validates all upstream freeze payloads before the train gate can
open dev.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

try:
    from . import train_tusz_tiered_burden_fine_search as implementation
except ImportError:
    import train_tusz_tiered_burden_fine_search as implementation


EXTRA_SOURCE_DEPENDENCIES = (
    "optimized_pipeline/enhanced_features.py",
    "optimized_pipeline/modeling.py",
    "optimized_pipeline/postprocessing.py",
    "train_tusz_tiered_burden_fine_search_frozen.py",
)
BOUND_SOURCE_DEPENDENCIES = tuple(
    dict.fromkeys(tuple(implementation.SOURCE_DEPENDENCIES) + EXTRA_SOURCE_DEPENDENCIES)
)


def _upstream_freeze_token_matches(protocol):
    expected = protocol.get("freeze_token")
    if not expected:
        return False
    values = dict(protocol)
    values.pop("freeze_token")
    safe = implementation.persistence.heads._json_safe(values)
    for separators in (None, (",", ":")):
        kwargs = {"sort_keys": True}
        if separators is not None:
            kwargs["separators"] = separators
        token = hashlib.sha256(
            json.dumps(safe, **kwargs).encode("utf-8")
        ).hexdigest()
        if token == expected:
            return True
    return False


def _verify_upstream_protocol(path):
    path = Path(path).resolve()
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if not _upstream_freeze_token_matches(protocol):
        raise ValueError(f"upstream freeze token does not match: {path}")
    expected_items = [protocol["source"]]
    expected_items.extend(protocol.get("train_input_fingerprints", {}).values())
    expected_items.extend(protocol.get("source_dependencies", {}).values())
    expected_items.extend(protocol.get("frozen_artifacts", {}).values())
    for expected in expected_items:
        actual = implementation.persistence.heads._fingerprint(expected["path"])
        if actual["sha256"] != expected["sha256"]:
            raise ValueError(f"upstream fingerprint changed: {expected['path']}")
    return True


def _protocol_root(protocol):
    artifacts = protocol.get("frozen_artifacts", {})
    for item in artifacts.values():
        candidate = Path(item["path"]).resolve()
        if candidate.name == "train_oof_tier_probabilities.npz":
            return candidate.parent
    raise ValueError("cannot determine v13 protocol root from frozen artifacts")


def _validate_v13_lineage_with_upstreams(
    v13_protocol, v13_oof, train_oof_path, v11_root, v12_root
):
    for root in (v11_root, v12_root, _protocol_root(v13_protocol)):
        _verify_upstream_protocol(Path(root) / "frozen_protocol.json")
    return implementation._original_v15_validate_v13_lineage(
        v13_protocol, v13_oof, train_oof_path, v11_root, v12_root
    )


def main():
    original_dependencies = implementation.SOURCE_DEPENDENCIES
    original_validate = implementation._validate_v13_lineage
    implementation._original_v15_validate_v13_lineage = original_validate
    implementation.SOURCE_DEPENDENCIES = BOUND_SOURCE_DEPENDENCIES
    implementation._validate_v13_lineage = _validate_v13_lineage_with_upstreams
    try:
        return implementation.main()
    finally:
        implementation.SOURCE_DEPENDENCIES = original_dependencies
        implementation._validate_v13_lineage = original_validate
        del implementation._original_v15_validate_v13_lineage


if __name__ == "__main__":
    main()
