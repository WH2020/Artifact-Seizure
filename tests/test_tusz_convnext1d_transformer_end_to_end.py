"""Contract tests for the independent causal ConvNeXt + Transformer ablation.

The planned model consumes 8-channel, 50 Hz EEG, forms one strictly-causal
token per second, and emits one logit per token.  It must never use a future
sample, another record, masked leads, or padded prefix content.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SEIZURE_DIR = ROOT / "Seizure_Detection"
if str(SEIZURE_DIR) not in sys.path:
    sys.path.insert(0, str(SEIZURE_DIR))

from optimized_pipeline.convnext1d_transformer_end_to_end import (  # noqa: E402
    CausalConvNeXtTransformer1DEndToEnd,
    ConvNeXtTransformer1DConfig,
    score_records_dense_cnn_transformer_streaming,
)


def _small_config(**overrides):
    """A CPU-fast valid configuration retaining the 8ch/50Hz/1Hz contract."""

    values = {
        "channels": 8,
        "sample_rate_hz": 50,
        "history_seconds": 30,
        "token_rate_hz": 1,
        "d_model": 16,
        "num_heads": 4,
        "num_layers": 1,
        "ffn_dim": 32,
        "conv_width": 8,
        "conv_depths": (1,),
        "conv_kernel_size": 3,
        "dropout": 0.0,
    }
    values.update(overrides)
    return ConvNeXtTransformer1DConfig(**values)


def _model(**overrides):
    torch.manual_seed(1234)
    return CausalConvNeXtTransformer1DEndToEnd(_small_config(**overrides)).eval()


def test_default_configuration_is_the_approved_tiny_transformer_contract():
    config = ConvNeXtTransformer1DConfig()
    assert config.channels == 8
    assert config.sample_rate_hz == 50
    assert config.history_seconds == 60
    assert config.token_rate_hz == 1
    assert config.d_model == 48
    assert config.num_heads == 4
    assert config.num_layers == 2
    assert config.ffn_dim == 96
    assert config.history_tokens == 60


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"channels": 7}, "channels"),
        ({"sample_rate_hz": 49}, "sample_rate_hz"),
        ({"history_seconds": 61}, "history_seconds"),
        ({"history_seconds": 29}, "history_seconds"),
        ({"token_rate_hz": 50}, "token_rate_hz"),
        ({"d_model": 47, "num_heads": 4}, "d_model"),
        ({"num_layers": 0}, "num_layers"),
        ({"ffn_dim": 0}, "ffn_dim"),
    ],
)
def test_configuration_rejects_out_of_contract_or_raw_rate_tokens(overrides, message):
    with pytest.raises(ValueError, match=message):
        _small_config(**overrides)


def test_dense_logit_shape_is_token_axis_and_forward_returns_last_valid_endpoint():
    model = _model()
    samples = 30 * 50
    signal = torch.randn(2, 8, samples)
    valid_mask = torch.ones(2, samples)
    valid_mask[1, -50:] = 0  # endpoint of row 1 is its preceding token.
    with torch.no_grad():
        logits = model.forward_logits_sequence(signal, valid_mask=valid_mask)
        endpoint = model(signal, valid_mask=valid_mask)
    assert logits.shape == (2, 30)
    assert endpoint.shape == (2,)
    torch.testing.assert_close(endpoint[0], logits[0, -1], rtol=0, atol=0)
    torch.testing.assert_close(endpoint[1], logits[1, -2], rtol=0, atol=0)


def test_future_perturbation_cannot_change_any_past_token_logit():
    model = _model()
    signal = torch.randn(1, 8, 30 * 50)
    changed = signal.clone()
    # Perturb token 21 onward; token endpoints 1..20 must be bit-identical.
    changed[:, :, 20 * 50 :] += 1_000 * torch.randn_like(changed[:, :, 20 * 50 :])
    with torch.no_grad():
        before = model.forward_logits_sequence(signal)
        after = model.forward_logits_sequence(changed)
    torch.testing.assert_close(before[:, :20], after[:, :20], rtol=0, atol=0)


def test_short_record_prefix_is_left_padded_and_never_reads_an_adjacent_record():
    model = _model()
    short = torch.randn(1, 8, 10 * 50)
    padded = torch.full((1, 8, 30 * 50), 7_777.0)
    padded[:, :, -10 * 50 :] = short
    valid_mask = torch.zeros(1, 30 * 50)
    valid_mask[:, -10 * 50 :] = 1
    changed_prefix = padded.clone()
    changed_prefix[:, :, : 20 * 50] = -9_999.0
    with torch.no_grad():
        baseline = model(padded, valid_mask=valid_mask)
        actual = model(changed_prefix, valid_mask=valid_mask)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)


def test_missing_lead_and_invalid_prefix_values_are_ignored():
    model = _model()
    signal = torch.randn(1, 8, 30 * 50)
    lead_mask = torch.ones(1, 8)
    lead_mask[:, 3] = 0
    valid_mask = torch.ones(1, 30 * 50)
    valid_mask[:, :50] = 0
    corrupted = signal.clone()
    corrupted[:, 3, :] = float("nan")
    corrupted[:, :, :50] = float("inf")
    zeroed = signal.clone()
    zeroed[:, 3, :] = 0
    zeroed[:, :, :50] = 0
    with torch.no_grad():
        expected = model(zeroed, lead_mask=lead_mask, valid_mask=valid_mask)
        actual = model(corrupted, lead_mask=lead_mask, valid_mask=valid_mask)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    effective_nan = zeroed.clone()
    effective_nan[:, 0, 100] = float("nan")
    with pytest.raises(ValueError, match="effective signal"):
        model(effective_nan, lead_mask=lead_mask, valid_mask=valid_mask)


def test_padded_token_content_cannot_change_valid_token_logits():
    model = _model()
    signal = torch.randn(1, 8, 30 * 50)
    valid_mask = torch.ones(1, 30 * 50)
    valid_mask[:, :10 * 50] = 0
    changed = signal.clone()
    changed[:, :, :10 * 50] = 123_456.0
    with torch.no_grad():
        baseline = model.forward_logits_sequence(signal, valid_mask=valid_mask)
        actual = model.forward_logits_sequence(changed, valid_mask=valid_mask)
    torch.testing.assert_close(actual[:, 10:], baseline[:, 10:], rtol=0, atol=0)


def test_eval_is_deterministic_and_parameter_budget_is_enforced():
    model = _model()
    signal = torch.randn(2, 8, 30 * 50)
    with torch.no_grad():
        first = model(signal)
        second = model(signal)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert sum(parameter.numel() for parameter in model.parameters()) <= 120_000


def test_batch_1_10_16_probability_roundoff_preserves_frozen_threshold_decisions():
    model = _model()
    generator = torch.Generator().manual_seed(4321)
    signal = torch.randn(16, 8, 30 * 50, generator=generator)
    lead_mask = torch.ones(16, 8)
    valid_mask = torch.ones(16, 30 * 50)
    with torch.no_grad():
        batch_1 = torch.cat(
            [
                torch.sigmoid(model(signal[index : index + 1], lead_mask[index : index + 1], valid_mask[index : index + 1]))
                for index in range(16)
            ]
        )
        batch_10 = torch.cat(
            [
                torch.sigmoid(model(signal[offset : offset + 10], lead_mask[offset : offset + 10], valid_mask[offset : offset + 10]))
                for offset in range(0, 16, 10)
            ]
        )
        batch_16 = torch.sigmoid(model(signal, lead_mask, valid_mask))
    assert float(torch.max(torch.abs(batch_1 - batch_16))) <= 1e-6
    assert float(torch.max(torch.abs(batch_10 - batch_16))) <= 1e-6
    threshold = 0.40237473249435424
    torch.testing.assert_close(batch_1 >= threshold, batch_16 >= threshold, rtol=0, atol=0)
    torch.testing.assert_close(batch_10 >= threshold, batch_16 >= threshold, rtol=0, atol=0)


def test_resource_metadata_reports_fixed_causal_token_and_parameter_contract():
    model = _model()
    metadata = model.resource_metadata(batch_size=1, history_seconds=60)
    assert metadata["causal"] is True
    assert metadata["sample_rate_hz"] == 50
    assert metadata["token_rate_hz"] == 1
    assert metadata["history_tokens"] == 60
    assert metadata["raw_tokens_rejected"] is True
    assert metadata["parameter_count"] == sum(
        parameter.numel() for parameter in model.parameters()
    )
    assert metadata["parameter_count"] <= 120_000
    assert metadata["attention_elements_per_head"] == 60 * 60
    assert metadata["activation_bytes_estimate"] > 0


class _SliceOnlySource:
    def __init__(self, recordings):
        self.recordings = recordings
        self.calls = []

    def read_slice(self, record, start, stop):
        key = int(record["record_code"])
        self.calls.append((key, int(start), int(stop)))
        values = self.recordings[key][:, int(start) : int(stop)].copy()
        return values, np.ones(8, dtype=np.float32), f"{key + 1:064x}"

    def read_record(self, _record):
        raise AssertionError("whole-record access is forbidden")


def _tiny_store():
    return SimpleNamespace(
        records=(
            {
                "record_code": 0,
                "patient_code": 10,
                "patient_id": "p10",
                "record_id": "r0",
                "windows": 6,
                "row_start": 0,
                "row_stop": 6,
            },
            {
                "record_code": 1,
                "patient_code": 11,
                "patient_id": "p11",
                "record_id": "r1",
                "windows": 4,
                "row_start": 6,
                "row_stop": 10,
            },
        )
    )


def test_streaming_scorer_covers_complete_record_axes_without_record_bleed():
    model = _model()
    generator = np.random.default_rng(12)
    recordings = {
        0: generator.normal(size=(8, 6 * 50)).astype(np.float32),
        1: generator.normal(size=(8, 4 * 50)).astype(np.float32),
    }
    source = _SliceOnlySource(recordings)
    result = score_records_dense_cnn_transformer_streaming(
        model,
        _tiny_store(),
        {10, 11},
        source,
        endpoint_batch_size=3,
    )
    np.testing.assert_array_equal(result.row_indices, np.arange(10, dtype=np.int64))
    assert result.probabilities.shape == (10,)
    assert np.isfinite(result.probabilities).all()
    assert result.record_codes == (0, 1)
    assert result.patient_codes == (10, 11)
    assert result.future_dependency_samples == 0
    assert all(0 <= start < stop <= recordings[code].shape[1] for code, start, stop in source.calls)
    assert {code for code, _start, _stop in source.calls} == {0, 1}
    assert len(source.calls) == 10
    for code, recording in recordings.items():
        record_calls = [
            (start, stop)
            for observed_code, start, stop in source.calls
            if observed_code == code
        ]
        assert record_calls == [
            (start, start + 50) for start in range(0, recording.shape[1], 50)
        ]


def test_streaming_scorer_future_changes_do_not_change_past_or_other_record():
    model = _model()
    generator = np.random.default_rng(99)
    baseline_recordings = {
        0: generator.normal(size=(8, 6 * 50)).astype(np.float32),
        1: generator.normal(size=(8, 4 * 50)).astype(np.float32),
    }
    baseline = score_records_dense_cnn_transformer_streaming(
        model,
        _tiny_store(),
        {10, 11},
        _SliceOnlySource(baseline_recordings),
        endpoint_batch_size=6,
    )
    changed_recordings = {key: value.copy() for key, value in baseline_recordings.items()}
    changed_recordings[0][:, 3 * 50 :] += 10_000
    changed = score_records_dense_cnn_transformer_streaming(
        model,
        _tiny_store(),
        {10, 11},
        _SliceOnlySource(changed_recordings),
        endpoint_batch_size=6,
    )
    np.testing.assert_array_equal(changed.probabilities[:3], baseline.probabilities[:3])
    np.testing.assert_array_equal(changed.probabilities[6:], baseline.probabilities[6:])
