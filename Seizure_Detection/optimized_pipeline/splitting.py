"""Deterministic group-level data splitting."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def grouped_train_validation_test_split(
    group_ids,
    labels=None,
    train_fraction=0.6,
    validation_fraction=0.2,
    random_state=42,
    max_attempts=1000,
):
    """Split complete groups without using test labels to choose the holdout.

    The test groups are frozen from the sorted group IDs and ``random_state``.
    Labels are used only to balance train and validation within the remaining
    development groups.
    """

    group_ids = np.asarray(group_ids).astype(str)
    if group_ids.ndim != 1:
        raise ValueError("group_ids must be one-dimensional")
    test_fraction = 1.0 - train_fraction - validation_fraction
    if min(train_fraction, validation_fraction, test_fraction) <= 0:
        raise ValueError("train, validation, and test fractions must be positive")

    groups = np.unique(group_ids)
    if groups.size < 3:
        raise ValueError("at least three groups are required")
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != group_ids.shape or not np.isin(labels, [0, 1]).all():
            raise ValueError("labels must be a binary array aligned with group_ids")

    group_sizes = np.asarray([(group_ids == group).sum() for group in groups], dtype=float)
    train_group_count = max(1, int(round(groups.size * train_fraction)))
    validation_group_count = max(1, int(round(groups.size * validation_fraction)))
    if train_group_count + validation_group_count >= groups.size:
        validation_group_count = 1
        train_group_count = groups.size - 2

    test_group_count = groups.size - train_group_count - validation_group_count
    fixed_permutation = np.random.default_rng(random_state).permutation(groups.size)
    test_group_indices = fixed_permutation[:test_group_count]
    development_group_indices = fixed_permutation[test_group_count:]

    test_size = float(group_sizes[test_group_indices].sum())
    if test_size == 0:
        raise ValueError("fixed test split is empty")

    best = None
    development_groups = groups[development_group_indices]
    development_group_sizes = group_sizes[development_group_indices]
    development_group_positives = (
        np.asarray(
            [labels[group_ids == group].sum() for group in development_groups],
            dtype=float,
        )
        if labels is not None
        else np.zeros(development_groups.size, dtype=float)
    )
    development_size = float(development_group_sizes.sum())
    development_fractions = np.asarray(
        [train_fraction, validation_fraction], dtype=float
    )
    development_fractions /= development_fractions.sum()
    target_sizes = development_fractions * development_size
    development_positives = (
        float(development_group_positives.sum())
        if labels is not None
        else 0.0
    )
    target_positives = development_fractions * development_positives

    for attempt in range(max_attempts):
        rng = np.random.default_rng(random_state + attempt + 1)
        permutation = rng.permutation(development_groups.size)
        train_group_indices = permutation[:train_group_count]
        validation_group_indices = permutation[train_group_count:]
        group_indices = (train_group_indices, validation_group_indices)
        actual_sizes = np.asarray(
            [development_group_sizes[index].sum() for index in group_indices],
            dtype=float,
        )
        if np.any(actual_sizes == 0):
            continue
        actual_positives = np.asarray(
            [development_group_positives[index].sum() for index in group_indices],
            dtype=float,
        )
        if labels is not None and np.any(
            (actual_positives == 0) | (actual_positives == actual_sizes)
        ):
            continue
        size_error = np.sum(np.abs(actual_sizes - target_sizes) / np.maximum(target_sizes, 1.0))
        positive_error = 0.0
        if labels is not None and development_positives > 0:
            positive_error = np.sum(
                np.abs(actual_positives - target_positives)
                / np.maximum(target_positives, 1.0)
            )
        signature = tuple(
            tuple(sorted(development_groups[index].tolist()))
            for index in group_indices
        )
        score = (size_error + positive_error, size_error, positive_error, signature)
        if best is None or score < best[0]:
            best = (score, group_indices)

    if best is not None:
        train_indices, validation_indices = best[1]
        return SplitIndices(
            train=np.flatnonzero(
                np.isin(group_ids, development_groups[train_indices])
            ),
            validation=np.flatnonzero(
                np.isin(group_ids, development_groups[validation_indices])
            ),
            test=np.flatnonzero(np.isin(group_ids, groups[test_group_indices])),
        )

    raise ValueError(
        "unable to create train and validation group splits with both classes"
    )
