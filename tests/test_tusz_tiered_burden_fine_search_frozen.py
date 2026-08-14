import hashlib
import json
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

import train_tusz_tiered_burden_fine_search_frozen as frozen


def _fingerprint(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_runtime_dependencies_are_added_to_the_frozen_manifest():
    assert {
        "optimized_pipeline/enhanced_features.py",
        "optimized_pipeline/modeling.py",
        "optimized_pipeline/postprocessing.py",
        "train_tusz_tiered_burden_fine_search_frozen.py",
    }.issubset(set(frozen.BOUND_SOURCE_DEPENDENCIES))


def test_upstream_protocol_token_and_bound_files_are_verified(tmp_path):
    paths = {}
    for name in ("source.py", "dependency.py", "artifact.npz"):
        path = tmp_path / name
        path.write_bytes(name.encode("ascii"))
        paths[name] = path
    values = {
        "source": _fingerprint(paths["source.py"]),
        "train_input_fingerprints": {},
        "source_dependencies": {
            "dependency.py": _fingerprint(paths["dependency.py"])
        },
        "frozen_artifacts": {"artifact.npz": _fingerprint(paths["artifact.npz"])},
    }
    token = hashlib.sha256(
        json.dumps(values, sort_keys=True).encode("utf-8")
    ).hexdigest()
    protocol_path = tmp_path / "frozen_protocol.json"
    protocol_path.write_text(
        json.dumps({**values, "freeze_token": token}), encoding="utf-8"
    )

    assert frozen._verify_upstream_protocol(protocol_path)
    paths["dependency.py"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="upstream fingerprint changed"):
        frozen._verify_upstream_protocol(protocol_path)
