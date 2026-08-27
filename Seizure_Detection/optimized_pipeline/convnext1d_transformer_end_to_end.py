"""Independent strictly-causal CNN + Tiny Transformer EEG detector.

The model is deliberately candidate-independent.  It consumes only a bounded
record-local EEG history, creates one causal token per complete second, and
uses a triangular attention mask.  XGBoost probabilities and candidate masks
are neither inputs nor dependencies of this module.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Protocol

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .convnext1d_end_to_end_single_fold import DenseScoreResult


MAX_TRAINABLE_PARAMETERS = 120_000


class CausalSliceSource(Protocol):
    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]: ...


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


class _CausalDepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            groups=channels,
            dilation=dilation,
            padding=0,
            bias=True,
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.conv(F.pad(values, (self.left_padding, 0)))


class _CausalConvNeXtBlock(nn.Module):
    def __init__(
        self,
        width: int,
        kernel_size: int,
        dilation: int,
        expansion: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.depthwise = _CausalDepthwiseConv1d(width, kernel_size, dilation)
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, width * expansion)
        self.project = nn.Linear(width * expansion, width)
        self.dropout = nn.Dropout(dropout)
        self.layer_scale = nn.Parameter(torch.full((width,), 1e-6))

    def forward(self, values: Tensor) -> Tensor:
        residual = values
        values = self.depthwise(values).transpose(1, 2)
        values = self.norm(values)
        values = self.expand(values)
        values = F.gelu(values)
        values = self.dropout(self.project(values))
        values = values * self.layer_scale
        return residual + values.transpose(1, 2)


def _causal_masked_mean(values: Tensor, valid_mask: Tensor, samples: int) -> Tensor:
    samples = min(int(samples), values.shape[-1])
    weighted = values * valid_mask[:, None, :]
    numerator = F.avg_pool1d(
        F.pad(weighted, (samples - 1, 0)), samples, stride=1
    ) * samples
    denominator = F.avg_pool1d(
        F.pad(valid_mask[:, None, :], (samples - 1, 0)), samples, stride=1
    ) * samples
    return numerator / denominator.clamp_min(1.0)


@dataclass(frozen=True)
class ConvNeXtTransformer1DConfig:
    """Frozen lightweight architecture and signal-axis contract."""

    channels: int = 8
    sample_rate_hz: int = 50
    history_seconds: int = 60
    token_rate_hz: int = 1
    local_seconds: tuple[int, int] = (2, 5)
    conv_width: int = 24
    conv_depths: tuple[int, ...] = (2, 2, 2)
    conv_kernel_size: int = 7
    conv_expansion: int = 4
    d_model: int = 48
    num_heads: int = 4
    num_layers: int = 2
    ffn_dim: int = 96
    dropout: float = 0.0
    decision_seconds: int = 1

    def __post_init__(self) -> None:
        if self.channels != 8:
            raise ValueError("channels must be the Ceribell-style 8-lead contract")
        if self.sample_rate_hz != 50:
            raise ValueError("sample_rate_hz must be 50")
        if not 30 <= self.history_seconds <= 60:
            raise ValueError("history_seconds must be in [30, 60]")
        if self.token_rate_hz != 1:
            raise ValueError("token_rate_hz must be 1; raw-rate attention is forbidden")
        if tuple(self.local_seconds) != (2, 5):
            raise ValueError("local_seconds must be the required (2, 5) scales")
        if self.decision_seconds != 1:
            raise ValueError("decision_seconds must be 1")
        if self.conv_width <= 0:
            raise ValueError("conv_width must be positive")
        if not self.conv_depths or any(
            isinstance(depth, bool) or int(depth) != depth or depth <= 0
            for depth in self.conv_depths
        ):
            raise ValueError("conv_depths must contain positive integers")
        if self.conv_kernel_size < 3 or self.conv_kernel_size % 2 == 0:
            raise ValueError("conv_kernel_size must be odd and at least 3")
        if self.conv_expansion <= 0:
            raise ValueError("conv_expansion must be positive")
        if self.d_model <= 0 or self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if not 1 <= self.num_layers <= 2:
            raise ValueError("num_layers must be one or two")
        if self.ffn_dim <= 0:
            raise ValueError("ffn_dim must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def samples_per_token(self) -> int:
        return self.sample_rate_hz // self.token_rate_hz

    @property
    def history_samples(self) -> int:
        return self.history_seconds * self.sample_rate_hz

    @property
    def history_tokens(self) -> int:
        return self.history_seconds * self.token_rate_hz


class _CausalTransformerBlock(nn.Module):
    """Pre-normalized encoder block with explicit future masking."""

    def __init__(self, config: ConvNeXtTransformer1DConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = nn.MultiheadAttention(
            config.d_model,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(config.dropout)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.ffn_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn_dim, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        values: Tensor,
        *,
        future_mask: Tensor,
        key_padding_mask: Tensor,
        valid_queries: Tensor,
    ) -> Tensor:
        normalized = self.attention_norm(values)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=future_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        values = values + self.attention_dropout(attended)
        values = values + self.ffn(self.ffn_norm(values))
        return values * valid_queries[:, :, None].to(values.dtype)


class CausalConvNeXtTransformer1DEndToEnd(nn.Module):
    """One-Hz dense causal detector with at most sixty attention tokens."""

    def __init__(
        self,
        config: ConvNeXtTransformer1DConfig = ConvNeXtTransformer1DConfig(),
    ) -> None:
        super().__init__()
        self.config = config
        self.stem = nn.Conv1d(
            config.channels, config.conv_width, kernel_size=1, bias=False
        )
        blocks: list[nn.Module] = []
        for stage, depth in enumerate(config.conv_depths):
            blocks.extend(
                _CausalConvNeXtBlock(
                    config.conv_width,
                    config.conv_kernel_size,
                    2**stage,
                    config.conv_expansion,
                    config.dropout,
                )
                for _ in range(depth)
            )
        self.conv_blocks = nn.Sequential(*blocks)
        self.token_projection = nn.Linear(config.conv_width * 3, config.d_model)
        self.bos_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.position_embedding = nn.Parameter(
            torch.zeros(1, config.history_tokens + 1, config.d_model)
        )
        self.transformer_blocks = nn.ModuleList(
            _CausalTransformerBlock(config) for _ in range(config.num_layers)
        )
        self.output_norm = nn.LayerNorm(config.d_model)
        self.output_head = nn.Linear(config.d_model, 1)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.trunc_normal_(self.bos_token, std=0.02)
        parameter_count = sum(parameter.numel() for parameter in self.parameters())
        if parameter_count > MAX_TRAINABLE_PARAMETERS:
            raise ValueError(
                f"model parameter count {parameter_count} exceeds "
                f"{MAX_TRAINABLE_PARAMETERS}"
            )

    @property
    def required_left_context_samples(self) -> int:
        # A fixed 60-second endpoint tensor contains the current sample and
        # every permitted historical sample, so the left context excludes only
        # that final current sample.
        return self.config.history_samples - 1

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _validate_inputs(
        self,
        signal: Tensor,
        lead_mask: Tensor | None,
        valid_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if signal.ndim != 3 or signal.shape[1] != self.config.channels:
            raise ValueError(
                f"signal must have shape (batch, {self.config.channels}, samples)"
            )
        batch, _, samples = signal.shape
        if samples <= 0 or samples > self.config.history_samples:
            raise ValueError("signal length must be within the configured history")
        if samples % self.config.samples_per_token != 0:
            raise ValueError("signal length must contain complete one-second tokens")
        if lead_mask is None:
            lead_mask = signal.new_ones((batch, self.config.channels))
        if valid_mask is None:
            valid_mask = signal.new_ones((batch, samples))
        if lead_mask.shape != (batch, self.config.channels):
            raise ValueError("lead_mask shape does not match signal")
        if valid_mask.shape != (batch, samples):
            raise ValueError("valid_mask shape does not match signal")
        for name, mask in (("lead_mask", lead_mask), ("valid_mask", valid_mask)):
            if not bool(torch.isfinite(mask).all()):
                raise ValueError(f"{name} must be finite")
            if not bool(((mask == 0) | (mask == 1)).all()):
                raise ValueError(f"{name} must be binary")
            if not bool((mask.sum(dim=1) >= 1).all()):
                raise ValueError(f"each input must have at least one active {name}")
        token_valid = valid_mask[:, self.config.samples_per_token - 1 :: self.config.samples_per_token]
        if not bool((token_valid.sum(dim=1) >= 1).all()):
            raise ValueError("each input must have at least one valid endpoint token")
        return lead_mask.to(signal.dtype), valid_mask.to(signal.dtype)

    def _token_features(
        self, signal: Tensor, lead_mask: Tensor, valid_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        effective = (lead_mask[:, :, None] == 1) & (valid_mask[:, None, :] == 1)
        if not bool(torch.isfinite(signal[effective]).all()):
            raise ValueError("effective signal samples must be finite")
        values = torch.where(effective, signal, torch.zeros_like(signal))
        values = self.conv_blocks(self.stem(values))
        values = values * valid_mask[:, None, :]
        local_2s = _causal_masked_mean(
            values,
            valid_mask,
            self.config.local_seconds[0] * self.config.sample_rate_hz,
        )
        local_5s = _causal_masked_mean(
            values,
            valid_mask,
            self.config.local_seconds[1] * self.config.sample_rate_hz,
        )
        fused = torch.cat((values, local_2s, local_5s), dim=1)
        endpoints = torch.arange(
            self.config.samples_per_token - 1,
            signal.shape[-1],
            self.config.samples_per_token,
            device=signal.device,
        )
        tokens = fused.index_select(2, endpoints).transpose(1, 2)
        tokens = self.token_projection(tokens)
        token_valid = valid_mask.index_select(1, endpoints) == 1
        return tokens * token_valid[:, :, None].to(tokens.dtype), token_valid

    def forward_logits_sequence(
        self,
        signal: Tensor,
        lead_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        lead_mask, valid_mask = self._validate_inputs(signal, lead_mask, valid_mask)
        tokens, token_valid = self._token_features(signal, lead_mask, valid_mask)
        batch, token_count, _ = tokens.shape
        bos = self.bos_token.expand(batch, -1, -1)
        values = torch.cat((bos, tokens), dim=1)
        values = values + self.position_embedding[:, : token_count + 1]
        valid_with_bos = torch.cat(
            (
                torch.ones((batch, 1), dtype=torch.bool, device=signal.device),
                token_valid,
            ),
            dim=1,
        )
        length = token_count + 1
        future_mask = torch.triu(
            torch.ones((length, length), dtype=torch.bool, device=signal.device),
            diagonal=1,
        )
        for block in self.transformer_blocks:
            values = block(
                values,
                future_mask=future_mask,
                key_padding_mask=~valid_with_bos,
                valid_queries=valid_with_bos,
            )
        logits = self.output_head(self.output_norm(values[:, 1:])).squeeze(-1)
        return torch.where(token_valid, logits, torch.zeros_like(logits))

    def forward(
        self,
        signal: Tensor,
        lead_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        logits = self.forward_logits_sequence(signal, lead_mask, valid_mask)
        if valid_mask is None:
            return logits[:, -1]
        endpoint_valid = (
            valid_mask[:, self.config.samples_per_token - 1 :: self.config.samples_per_token]
            > 0
        )
        reverse_index = torch.argmax(
            endpoint_valid.flip(dims=(1,)).to(torch.int64), dim=1
        )
        last_index = endpoint_valid.shape[1] - 1 - reverse_index
        return logits.gather(1, last_index[:, None]).squeeze(1)

    def probabilities(
        self,
        signal: Tensor,
        lead_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        return torch.sigmoid(self(signal, lead_mask, valid_mask))

    def resource_metadata(
        self, *, batch_size: int, history_seconds: int | None = None
    ) -> Mapping[str, int | bool]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        seconds = self.config.history_seconds if history_seconds is None else history_seconds
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, int)
            or not 30 <= seconds <= 60
        ):
            raise ValueError("history_seconds must be an integer in [30, 60]")
        tokens = seconds * self.config.token_rate_hz
        samples = seconds * self.config.sample_rate_hz
        float_bytes = 4
        input_bytes = batch_size * self.config.channels * samples * float_bytes
        conv_bytes = (
            batch_size
            * self.config.conv_width
            * samples
            * float_bytes
            * (len(self.conv_blocks) + 4)
        )
        attention_bytes = (
            batch_size
            * self.config.num_layers
            * self.config.num_heads
            * (tokens + 1) ** 2
            * float_bytes
        )
        token_bytes = (
            batch_size
            * self.config.num_layers
            * (tokens + 1)
            * self.config.d_model
            * float_bytes
            * 6
        )
        return {
            "causal": True,
            "sample_rate_hz": self.config.sample_rate_hz,
            "token_rate_hz": self.config.token_rate_hz,
            "history_tokens": tokens,
            "raw_tokens_rejected": True,
            "parameter_count": self.parameter_count,
            "parameter_limit": MAX_TRAINABLE_PARAMETERS,
            "attention_elements_per_head": tokens * tokens,
            "activation_bytes_estimate": int(
                input_bytes + conv_bytes + attention_bytes + token_bytes
            ),
        }


def score_records_dense_cnn_transformer_streaming(
    model: CausalConvNeXtTransformer1DEndToEnd,
    store: object,
    patient_codes: set[int],
    source: CausalSliceSource,
    *,
    endpoint_batch_size: int = 10,
) -> DenseScoreResult:
    """Score complete timelines without even physically prefetching the future.

    Records are processed in small duration-sorted groups.  At second ``t``
    each active record reads exactly its next one-second slice ``[t-1, t)``;
    a record-local rolling history is then scored in a batch with other
    records at the same relative endpoint.  Thus every source request and
    every model tensor end at the decision being produced.  No whole-record
    source API or cross-record state is used.
    """

    if not patient_codes:
        raise ValueError("patient_codes must be nonempty")
    if (
        isinstance(endpoint_batch_size, bool)
        or not isinstance(endpoint_batch_size, int)
        or endpoint_batch_size <= 0
    ):
        raise ValueError("endpoint_batch_size must be a positive integer")
    requested = {int(code) for code in patient_codes}
    records = [
        record
        for record in store.records
        if int(record["patient_code"]) in requested
    ]
    if not records:
        raise ValueError("requested patient set contains no records")

    probability_by_record: dict[int, np.ndarray] = {}
    fingerprint_by_record: dict[int, str] = {}
    observed_patients: set[int] = set()
    history_samples = model.config.history_samples
    samples_per_token = model.config.samples_per_token
    device = _model_device(model)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            processing_records = sorted(
                records,
                key=lambda record: (
                    -int(record["windows"]),
                    int(record["record_code"]),
                ),
            )
            for group_start in range(
                0, len(processing_records), endpoint_batch_size
            ):
                group = processing_records[
                    group_start : group_start + endpoint_batch_size
                ]
                group_size = len(group)
                windows_axis = np.asarray(
                    [int(record["windows"]) for record in group], dtype=np.int64
                )
                for record, windows in zip(group, windows_axis.tolist()):
                    if (
                        windows <= 0
                        or int(record["row_stop"]) - int(record["row_start"])
                        != windows
                    ):
                        raise ValueError("record timeline metadata is invalid")

                histories = np.zeros(
                    (
                        group_size,
                        model.config.channels,
                        history_samples,
                    ),
                    dtype=np.float32,
                )
                valid_histories = np.zeros(
                    (group_size, history_samples), dtype=np.float32
                )
                lead_masks = np.zeros(
                    (group_size, model.config.channels), dtype=np.float32
                )
                observed_masks: list[np.ndarray | None] = [None] * group_size
                observed_fingerprints: list[str | None] = [None] * group_size
                group_probabilities = [
                    np.empty(int(windows), dtype=np.float32)
                    for windows in windows_axis.tolist()
                ]

                for step in range(int(windows_axis[0])):
                    active_count = int(np.count_nonzero(windows_axis > step))
                    if active_count <= 0:
                        raise RuntimeError("duration-sorted record group is invalid")
                    source_start = step * samples_per_token
                    source_stop = source_start + samples_per_token
                    for position in range(active_count):
                        record = group[position]
                        values_raw, mask_raw, digest_raw = source.read_slice(
                            record, source_start, source_stop
                        )
                        values = np.asarray(values_raw, dtype=np.float32)
                        lead_mask = np.asarray(mask_raw, dtype=np.float32)
                        if values.shape != (
                            model.config.channels,
                            samples_per_token,
                        ):
                            raise ValueError(
                                "one-second signal slice shape disagrees with request"
                            )
                        if (
                            lead_mask.shape != (model.config.channels,)
                            or not np.isfinite(lead_mask).all()
                            or not np.isin(lead_mask, (0, 1)).all()
                            or not bool(lead_mask.any())
                        ):
                            raise ValueError("signal slice lead mask is invalid")
                        if not np.isfinite(values[lead_mask.astype(bool)]).all():
                            raise ValueError(
                                "active signal slice contains nonfinite values"
                            )
                        fingerprint = _full_sha256(
                            digest_raw, "streaming endpoint source fingerprint"
                        )
                        if observed_masks[position] is None:
                            observed_masks[position] = lead_mask.copy()
                            observed_fingerprints[position] = fingerprint
                            lead_masks[position] = lead_mask
                        elif (
                            not np.array_equal(
                                observed_masks[position], lead_mask
                            )
                            or observed_fingerprints[position] != fingerprint
                        ):
                            raise RuntimeError(
                                "source identity changed between exact endpoint reads"
                            )

                        histories[position, :, :-samples_per_token] = histories[
                            position, :, samples_per_token:
                        ]
                        histories[position, :, -samples_per_token:] = values
                        valid_histories[
                            position, :-samples_per_token
                        ] = valid_histories[position, samples_per_token:]
                        valid_histories[position, -samples_per_token:] = 1.0

                    signal_tensor = torch.from_numpy(
                        histories[:active_count]
                    ).to(device)
                    valid_tensor = torch.from_numpy(
                        valid_histories[:active_count]
                    ).to(device)
                    lead_tensor = torch.from_numpy(
                        lead_masks[:active_count]
                    ).to(device)
                    probabilities = torch.sigmoid(
                        model(signal_tensor, lead_tensor, valid_tensor)
                    ).detach().to("cpu", torch.float32).numpy()
                    if probabilities.shape != (active_count,) or not np.isfinite(
                        probabilities
                    ).all():
                        raise RuntimeError(
                            "exact endpoint batch produced invalid probabilities"
                        )
                    for position, probability in enumerate(
                        probabilities.tolist()
                    ):
                        group_probabilities[position][step] = probability

                for position, record in enumerate(group):
                    record_code = int(record["record_code"])
                    fingerprint = observed_fingerprints[position]
                    values = group_probabilities[position]
                    if (
                        fingerprint is None
                        or values.shape != (int(record["windows"]),)
                        or not np.isfinite(values).all()
                    ):
                        raise RuntimeError(
                            "record exact-causal scoring coverage is incomplete"
                        )
                    if record_code in probability_by_record:
                        raise RuntimeError("record was scored more than once")
                    probability_by_record[record_code] = values
                    fingerprint_by_record[record_code] = fingerprint
                    observed_patients.add(int(record["patient_code"]))
    finally:
        model.train(was_training)

    if observed_patients != requested:
        raise RuntimeError("dense scorer did not cover the exact patient set")
    rows_output: list[np.ndarray] = []
    probability_output: list[np.ndarray] = []
    record_output: list[int] = []
    source_fingerprints: list[str] = []
    for record in records:
        record_code = int(record["record_code"])
        row_start = int(record["row_start"])
        row_stop = int(record["row_stop"])
        rows_output.append(np.arange(row_start, row_stop, dtype=np.int64))
        probability_output.append(probability_by_record[record_code])
        record_output.append(record_code)
        source_fingerprints.append(fingerprint_by_record[record_code])
    row_axis = np.concatenate(rows_output)
    probability_axis = np.concatenate(probability_output)
    if (
        row_axis.size == 0
        or np.any(np.diff(row_axis) <= 0)
        or not np.isfinite(probability_axis).all()
    ):
        raise RuntimeError("dense scoring axis is invalid")
    return DenseScoreResult(
        row_indices=_readonly(row_axis),
        probabilities=_readonly(probability_axis),
        record_codes=tuple(record_output),
        patient_codes=tuple(sorted(observed_patients)),
        source_sha256=hashlib.sha256(
            json.dumps(source_fingerprints, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        future_dependency_samples=0,
    )


__all__ = [
    "CausalConvNeXtTransformer1DEndToEnd",
    "CausalSliceSource",
    "ConvNeXtTransformer1DConfig",
    "MAX_TRAINABLE_PARAMETERS",
    "score_records_dense_cnn_transformer_streaming",
]
