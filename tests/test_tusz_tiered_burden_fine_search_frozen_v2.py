import importlib
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))


def _fingerprint(path):
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
    }


def _write_protocol(root, token_scheme="default"):
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("source.py", "train.npz", "dependency.py", "artifact.npz"):
        path = root / name
        path.write_bytes(name.encode("ascii"))
        files[name] = path
    values = {
        "source": _fingerprint(files["source.py"]),
        "train_input_fingerprints": {"train": _fingerprint(files["train.npz"])},
        "source_dependencies": {
            "dependency.py": _fingerprint(files["dependency.py"])
        },
        "frozen_artifacts": {
            "artifact.npz": _fingerprint(files["artifact.npz"])
        },
    }
    separators = (",", ":") if token_scheme == "compact" else None
    dump_kwargs = {"sort_keys": True}
    if separators is not None:
        dump_kwargs["separators"] = separators
    token = hashlib.sha256(
        json.dumps(values, **dump_kwargs).encode("utf-8")
    ).hexdigest()
    protocol = {**values, "freeze_token": token}
    protocol_path = root / "frozen_protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    return protocol_path, protocol, files


def test_fingerprint_streams_files_larger_than_four_mib_without_read_bytes(
    tmp_path, monkeypatch
):
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    payload = bytes(range(256)) * (4 * 1024 * 1024 // 256) + b"round-3-tail"
    artifact = tmp_path / "large-upstream.npz"
    artifact.write_bytes(payload)
    expected = {
        "path": str(artifact.resolve()),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }

    def forbid_read_bytes(_):
        raise AssertionError("fingerprinting must not load the whole file")

    monkeypatch.setattr(Path, "read_bytes", forbid_read_bytes)

    assert frozen_v2._fingerprint(artifact) == expected


def test_v2_dependency_list_contains_exactly_the_required_thirteen_files():
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )

    assert len(frozen_v2.BOUND_SOURCE_DEPENDENCIES) == 13
    assert set(frozen_v2.BOUND_SOURCE_DEPENDENCIES) == {
        "optimized_pipeline/burden.py",
        "optimized_pipeline/calibration.py",
        "optimized_pipeline/contracts.py",
        "train_tusz_burden_head.py",
        "train_tusz_direct_burden_regression.py",
        "train_tusz_official_baseline.py",
        "train_tusz_sequential_confirmation.py",
        "train_tusz_tiered_burden_heads.py",
        "train_tusz_tiered_burden_persistence.py",
        "optimized_pipeline/enhanced_features.py",
        "optimized_pipeline/modeling.py",
        "optimized_pipeline/postprocessing.py",
        "train_tusz_tiered_burden_fine_search_frozen_v2.py",
    }


def test_private_implementations_are_distinct_without_mutating_original_v15():
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    original = importlib.import_module("train_tusz_tiered_burden_fine_search")
    original_dependencies = original.SOURCE_DEPENDENCIES
    original_load = original._load_v13_oof
    original_lineage = original._validate_v13_lineage

    first = frozen_v2._new_private_implementation()
    second = frozen_v2._new_private_implementation()

    assert first is not second
    assert first is not original
    assert second is not original
    assert first._load_v13_oof is not second._load_v13_oof
    assert first._validate_v13_lineage is not second._validate_v13_lineage
    assert first.SOURCE_DEPENDENCIES == frozen_v2.BOUND_SOURCE_DEPENDENCIES
    assert second.SOURCE_DEPENDENCIES == frozen_v2.BOUND_SOURCE_DEPENDENCIES
    assert original.SOURCE_DEPENDENCIES is original_dependencies
    assert original._load_v13_oof is original_load
    assert original._validate_v13_lineage is original_lineage


@pytest.mark.parametrize("token_scheme", ["default", "compact"])
def test_upstream_protocol_accepts_both_actual_token_serializations(
    tmp_path, token_scheme
):
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    protocol_path, protocol, _ = _write_protocol(tmp_path, token_scheme)

    assert frozen_v2._verify_upstream_protocol(protocol_path) == protocol


@pytest.mark.parametrize("token_value", [None, "0" * 64])
def test_upstream_protocol_rejects_missing_or_altered_token(tmp_path, token_value):
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    protocol_path, protocol, _ = _write_protocol(tmp_path)
    if token_value is None:
        del protocol["freeze_token"]
    else:
        protocol["freeze_token"] = token_value
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")

    with pytest.raises(ValueError, match="freeze token"):
        frozen_v2._verify_upstream_protocol(protocol_path)


@pytest.mark.parametrize(
    "mutated_file", ["source.py", "train.npz", "dependency.py", "artifact.npz"]
)
def test_upstream_protocol_rejects_mutation_in_every_bound_file_group(
    tmp_path, mutated_file
):
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    protocol_path, _, files = _write_protocol(tmp_path, "compact")
    files[mutated_file].write_bytes(b"changed")

    with pytest.raises(ValueError, match="upstream fingerprint changed"):
        frozen_v2._verify_upstream_protocol(protocol_path)


def test_v13_hook_validates_exact_selected_protocol_not_embedded_artifact_root(
    tmp_path,
):
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    old_protocol_path, old_protocol, _ = _write_protocol(
        tmp_path / "old-v13", "compact"
    )
    selected_root = tmp_path / "selected-v13-copy"
    selected_root.mkdir()
    selected_protocol = {**old_protocol, "freeze_token": "0" * 64}
    (selected_root / "frozen_protocol.json").write_text(
        json.dumps(selected_protocol), encoding="utf-8"
    )

    def must_not_load(_):
        raise AssertionError("original loader ran before exact protocol validation")

    implementation = SimpleNamespace(
        _load_v13_oof=must_not_load,
        _validate_v13_lineage=lambda *args: True,
    )
    frozen_v2._bind_validation_hooks(implementation)

    assert old_protocol_path.is_file()
    with pytest.raises(ValueError, match="freeze token"):
        implementation._load_v13_oof(selected_root)


def test_v13_hook_rejects_original_loader_protocol_path_mismatch(tmp_path):
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    selected_root = tmp_path / "selected-v13"
    _, protocol, _ = _write_protocol(selected_root, "compact")
    other_path = tmp_path / "other-v13" / "frozen_protocol.json"
    implementation = SimpleNamespace(
        _load_v13_oof=lambda _: (protocol, other_path, "oof", {}, "ordered"),
        _validate_v13_lineage=lambda *args: True,
    )
    frozen_v2._bind_validation_hooks(implementation)

    with pytest.raises(ValueError, match="v13 protocol path mismatch"):
        implementation._load_v13_oof(selected_root)


def test_v13_hook_rejects_payload_changed_during_original_load(tmp_path):
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    selected_root = tmp_path / "selected-v13"
    protocol_path, protocol, _ = _write_protocol(selected_root, "compact")
    changed_payload = {**protocol, "status": "changed-after-validation"}
    implementation = SimpleNamespace(
        _load_v13_oof=lambda _: (
            changed_payload,
            protocol_path,
            "oof",
            {},
            "ordered",
        ),
        _validate_v13_lineage=lambda *args: True,
    )
    frozen_v2._bind_validation_hooks(implementation)

    with pytest.raises(ValueError, match="v13 protocol payload mismatch"):
        implementation._load_v13_oof(selected_root)


def test_lineage_hook_validates_exact_v11_and_v12_protocols_before_delegate(
    tmp_path,
):
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    v11_root = tmp_path / "v11"
    v12_root = tmp_path / "v12"
    _write_protocol(v11_root, "default")
    _, _, v12_files = _write_protocol(v12_root, "default")
    delegated = object()

    def original_lineage(*args):
        return delegated

    implementation = SimpleNamespace(
        _load_v13_oof=lambda *args: None,
        _validate_v13_lineage=original_lineage,
    )
    frozen_v2._bind_validation_hooks(implementation)

    assert (
        implementation._validate_v13_lineage(
            {}, {}, tmp_path / "train.npz", v11_root, v12_root
        )
        is delegated
    )

    v12_files["dependency.py"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="upstream fingerprint changed"):
        implementation._validate_v13_lineage(
            {}, {}, tmp_path / "train.npz", v11_root, v12_root
        )


def test_main_constructs_a_new_private_implementation_on_every_call(monkeypatch):
    frozen_v2 = importlib.import_module(
        "train_tusz_tiered_burden_fine_search_frozen_v2"
    )
    created = []

    def new_implementation():
        result = len(created) + 1
        implementation = SimpleNamespace(main=lambda: result)
        created.append(implementation)
        return implementation

    monkeypatch.setattr(
        frozen_v2, "_new_private_implementation", new_implementation
    )

    assert frozen_v2.main() == 1
    assert frozen_v2.main() == 2
    assert len(created) == 2
    assert created[0] is not created[1]
