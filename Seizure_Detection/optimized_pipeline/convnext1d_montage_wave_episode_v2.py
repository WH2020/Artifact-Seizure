"""Strict-causal episode persistence for ConvNeXt waveform confirmation."""

from __future__ import annotations

import numpy as np


def _validated_vectors(
    scores: np.ndarray, candidate_decisions: np.ndarray, record_codes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(scores)
    candidate = np.asarray(candidate_decisions)
    records = np.asarray(record_codes)
    if (
        values.ndim != 1
        or values.size == 0
        or candidate.shape != values.shape
        or records.shape != values.shape
        or candidate.dtype.kind not in "bui"
        or records.dtype.kind not in "iu"
        or not np.isfinite(values).all()
        or np.any((values < 0.0) | (values > 1.0))
        or not np.isin(candidate, [0, 1]).all()
    ):
        raise ValueError("episode scores must be finite aligned probabilities and decisions")
    seen: set[int] = set()
    previous: int | None = None
    for code_raw in records:
        code = int(code_raw)
        if code != previous:
            if code in seen:
                raise ValueError("record codes must form contiguous non-reentering segments")
            seen.add(code)
            previous = code
    return values, candidate.astype(bool, copy=False), records


def causal_candidate_episode_max_v2(
    scores: np.ndarray,
    candidate_decisions: np.ndarray,
    record_codes: np.ndarray,
) -> np.ndarray:
    """Keep the past maximum score within each current candidate episode.

    The state resets immediately at a noncandidate row or record boundary.  No
    earlier row is backfilled, so every output depends only on current/history
    inputs and a noncandidate input can never become positive.
    """

    values, candidate, records = _validated_vectors(
        scores, candidate_decisions, record_codes
    )
    output = np.zeros(values.size, dtype=np.float32)
    peak = 0.0
    previous_record: int | None = None
    for index in range(values.size):
        record = int(records[index])
        if record != previous_record or not candidate[index]:
            peak = 0.0
        if candidate[index]:
            peak = max(peak, float(values[index]))
            output[index] = peak
        previous_record = record
    output.flags.writeable = False
    return output


def count_positive_runs_v2(
    decisions: np.ndarray, record_codes: np.ndarray
) -> int:
    """Count record-bounded positive runs for fragmentation diagnostics."""

    decision = np.asarray(decisions)
    records = np.asarray(record_codes)
    dummy = np.zeros(decision.shape, dtype=np.float32)
    _values, binary, checked_records = _validated_vectors(dummy, decision, records)
    starts = binary & np.r_[
        True,
        (~binary[:-1]) | (checked_records[1:] != checked_records[:-1]),
    ]
    return int(np.count_nonzero(starts))


__all__ = ["causal_candidate_episode_max_v2", "count_positive_runs_v2"]
