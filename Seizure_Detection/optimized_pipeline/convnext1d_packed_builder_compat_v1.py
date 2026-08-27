"""Opt-in compatibility binding for the authenticated v1 packed EEG build.

The packed bundle predates later loader-only edits to ``convnext1d_confirmation``.
This module authenticates the exact builder hashes recorded in that immutable
manifest while leaving every manifest, index, shard, range, finite-value, and
TOCTOU check in the normal loader enabled.  The default loader remains strict
against the current runtime source unless callers explicitly use this wrapper.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from . import convnext1d_confirmation as packed_core


FROZEN_PACKED_BUILDER_CODE_SHA256: Mapping[str, str] = MappingProxyType(
    {
        "core": "cf3d0b38f0dd6da279f41eaeec20c9c48b4aa1568b9c3f106e0252b622e04b71",
        "nested_loader": "ca1941b443da7cf7ebaa15b0bc862b7fc0f8c150cbd9daac1d8e7f0be943bd5b",
        "preparer": "f24f0e87521013d117c444171d31a865dc6d1f2d17cf952f586c97e1ccb42856",
    }
)


def load_packed_signal_source_focal_compat_v1(*args, **kwargs):
    """Call the normal loader with the one frozen historical builder contract."""

    if "expected_builder_code_sha256" in kwargs:
        raise ValueError("focal packed compatibility builder contract is immutable")
    return packed_core.load_packed_signal_source(
        *args,
        **kwargs,
        expected_builder_code_sha256=FROZEN_PACKED_BUILDER_CODE_SHA256,
    )


__all__ = [
    "FROZEN_PACKED_BUILDER_CODE_SHA256",
    "load_packed_signal_source_focal_compat_v1",
]
