"""Robust four-channel features shared by artifact and seizure models."""

import numpy as np


FEATURE_SCHEMA_ID = "temporal4_robust40_v1"
CERIBELL_FEATURE_SCHEMA_ID = "ceribell8_robust80_v1"
FEATURE_BLOCK_WINDOWS = 2048
ROBUST_FEATURES_PER_CHANNEL = 10
CERIBELL_CHANNEL_COUNT = 8
CERIBELL_FEATURE_COUNT = CERIBELL_CHANNEL_COUNT * ROBUST_FEATURES_PER_CHANNEL


def _haar_energies(signal, levels=4):
    approximation = np.asarray(signal, dtype=float)
    detail_energies = []
    for _ in range(levels):
        usable = approximation.shape[0] - approximation.shape[0] % 2
        if usable < 2:
            detail_energies.append(0.0)
            continue
        even = approximation[:usable:2]
        odd = approximation[1:usable:2]
        approximation = (even + odd) / np.sqrt(2.0)
        detail = (even - odd) / np.sqrt(2.0)
        detail_energies.append(float(np.dot(detail, detail)))
    approximation_energy = float(np.dot(approximation, approximation))
    return np.asarray([approximation_energy] + detail_energies[::-1], dtype=float)


def _spectral_entropy(signal):
    spectrum = np.abs(np.fft.rfft(signal)) ** 2
    total = float(spectrum.sum())
    if total <= 0:
        return 0.0
    probabilities = spectrum / total
    probabilities = probabilities[probabilities > 0]
    if probabilities.size <= 1:
        return 0.0
    return float(-(probabilities * np.log(probabilities)).sum() / np.log(spectrum.size))


def _channel_features(signal, sampling_rate_hz):
    signal = np.asarray(signal, dtype=float)
    centered = signal - np.median(signal)
    rms = np.sqrt(np.mean(centered * centered))
    robust_range = np.percentile(centered, 95) - np.percentile(centered, 5)
    line_length = np.mean(np.abs(np.diff(centered))) if centered.size > 1 else 0.0

    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    frequencies = np.fft.rfftfreq(centered.size, d=1.0 / sampling_rate_hz)
    spectral_total = float(spectrum.sum())
    high_frequency_ratio = (
        float(spectrum[frequencies >= 80.0].sum()) / spectral_total
        if spectral_total > 0
        else 0.0
    )

    haar = _haar_energies(centered, levels=4)
    haar_total = float(haar.sum())
    relative_haar = haar / haar_total if haar_total > 0 else np.zeros_like(haar)

    return np.concatenate(
        (
            np.asarray(
                [
                    np.log1p(rms),
                    np.log1p(max(robust_range, 0.0)),
                    line_length / (rms + 1e-8),
                    _spectral_entropy(centered),
                    high_frequency_ratio,
                ]
            ),
            relative_haar,
        )
    )


def _window_features(windows, sampling_rate_hz):
    centered = windows - np.median(windows, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(centered * centered, axis=1))
    robust_range = np.percentile(centered, 95, axis=1) - np.percentile(centered, 5, axis=1)
    line_length = np.mean(np.abs(np.diff(centered, axis=1)), axis=1)

    spectrum = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    spectral_total = spectrum.sum(axis=1)
    probabilities = np.divide(
        spectrum,
        spectral_total[:, None, :],
        out=np.zeros_like(spectrum),
        where=spectral_total[:, None, :] > 0,
    )
    log_probabilities = np.zeros_like(probabilities)
    positive = probabilities > 0
    log_probabilities[positive] = np.log(probabilities[positive])
    entropy_denominator = np.log(spectrum.shape[1])
    spectral_entropy = -(probabilities * log_probabilities).sum(axis=1) / entropy_denominator

    frequencies = np.fft.rfftfreq(centered.shape[1], d=1.0 / sampling_rate_hz)
    high_frequency_energy = spectrum[:, frequencies >= 80.0, :].sum(axis=1)
    high_frequency_ratio = np.divide(
        high_frequency_energy,
        spectral_total,
        out=np.zeros_like(high_frequency_energy),
        where=spectral_total > 0,
    )

    approximation = centered
    detail_energies = []
    for _ in range(4):
        usable = approximation.shape[1] - approximation.shape[1] % 2
        even = approximation[:, :usable:2, :]
        odd = approximation[:, 1:usable:2, :]
        approximation = (even + odd) / np.sqrt(2.0)
        detail = (even - odd) / np.sqrt(2.0)
        detail_energies.append(np.sum(detail * detail, axis=1))
    haar = np.stack(
        [np.sum(approximation * approximation, axis=1)] + detail_energies[::-1],
        axis=2,
    )
    haar_total = haar.sum(axis=2, keepdims=True)
    relative_haar = np.divide(
        haar,
        haar_total,
        out=np.zeros_like(haar),
        where=haar_total > 0,
    )

    base = np.stack(
        [
            np.log1p(rms),
            np.log1p(np.maximum(robust_range, 0.0)),
            line_length / (rms + 1e-8),
            spectral_entropy,
            high_frequency_ratio,
        ],
        axis=2,
    )
    return np.concatenate([base, relative_haar], axis=2)


def extract_robust_features(data, sampling_rate_hz, window_seconds=1.0):
    """Extract 40 domain-robust features from four EEG channels.

    Parameters
    ----------
    data:
        Array shaped ``(samples, 4)``. Values should use one consistent unit.
    sampling_rate_hz:
        Sampling rate of ``data``.
    window_seconds:
        Non-overlapping window duration. One second is the recommended shared
        operating point for artifact and seizure models.
    """

    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError("data must have shape (samples, 4)")
    if not np.isfinite(data).all():
        raise ValueError("data must contain only finite samples")
    if sampling_rate_hz <= 0 or window_seconds <= 0:
        raise ValueError("sampling_rate_hz and window_seconds must be positive")

    window_samples = int(round(sampling_rate_hz * window_seconds))
    if window_samples < 16:
        raise ValueError("each window must contain at least 16 samples")
    window_count = data.shape[0] // window_samples
    complete = data[: window_count * window_samples]
    windows = complete.reshape(window_count, window_samples, 4)
    features = np.empty((window_count, 40), dtype=np.float64)
    for start in range(0, window_count, FEATURE_BLOCK_WINDOWS):
        stop = min(start + FEATURE_BLOCK_WINDOWS, window_count)
        features[start:stop] = _window_features(
            windows[start:stop], sampling_rate_hz
        ).reshape(stop - start, 40)
    return features


def extract_ceribell_features(data, sampling_rate_hz, window_seconds=1.0):
    """Extract 80 domain-robust features from eight Ceribell EEG channels.

    The output stores the ten robust features for each input channel
    consecutively, preserving the input channel order.
    """

    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] != CERIBELL_CHANNEL_COUNT:
        raise ValueError(f"data must have shape (samples, {CERIBELL_CHANNEL_COUNT})")
    if not np.isfinite(data).all():
        raise ValueError("data must contain only finite samples")
    if sampling_rate_hz <= 0 or window_seconds <= 0:
        raise ValueError("sampling_rate_hz and window_seconds must be positive")

    window_samples = int(round(sampling_rate_hz * window_seconds))
    if window_samples < 16:
        raise ValueError("each window must contain at least 16 samples")
    window_count = data.shape[0] // window_samples
    complete = data[: window_count * window_samples]
    windows = complete.reshape(window_count, window_samples, CERIBELL_CHANNEL_COUNT)
    features = np.empty((window_count, CERIBELL_FEATURE_COUNT), dtype=np.float64)
    for start in range(0, window_count, FEATURE_BLOCK_WINDOWS):
        stop = min(start + FEATURE_BLOCK_WINDOWS, window_count)
        features[start:stop] = _window_features(
            windows[start:stop], sampling_rate_hz
        ).reshape(stop - start, CERIBELL_FEATURE_COUNT)
    return features


def make_window_labels(sample_labels, sampling_rate_hz, window_seconds=1.0, min_fraction=0.5):
    """Convert sample labels into complete-window binary labels."""

    sample_labels = np.asarray(sample_labels)
    if sample_labels.ndim != 1 or not np.isin(sample_labels, [0, 1]).all():
        raise ValueError("sample_labels must be a one-dimensional binary array")
    if not 0 < min_fraction <= 1:
        raise ValueError("min_fraction must be in (0, 1]")
    window_samples = int(round(sampling_rate_hz * window_seconds))
    if window_samples <= 0:
        raise ValueError("window size must be positive")
    window_count = sample_labels.size // window_samples
    if window_count == 0:
        return np.empty(0, dtype=np.int8)
    complete = sample_labels[: window_count * window_samples]
    fractions = complete.reshape(window_count, window_samples).mean(axis=1)
    return (fractions >= min_fraction).astype(np.int8)
