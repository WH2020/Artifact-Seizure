"""Small dependency-free probability calibration utilities."""

from dataclasses import dataclass

import numpy as np


def _sigmoid(values):
    values = np.clip(values, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-values))


@dataclass
class PlattCalibrator:
    slope: float = 1.0
    intercept: float = 0.0
    fitted: bool = False

    def fit(
        self,
        probabilities,
        labels,
        max_iterations=100,
        l2=1e-3,
        sample_weight=None,
    ):
        probabilities = np.asarray(probabilities, dtype=float)
        labels = np.asarray(labels, dtype=float)
        if probabilities.ndim != 1 or labels.shape != probabilities.shape:
            raise ValueError("probabilities and labels must be one-dimensional and aligned")
        if not np.isfinite(probabilities).all() or not np.isfinite(labels).all():
            raise ValueError("probabilities and labels must be finite")
        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("probabilities must be in [0, 1]")
        if not np.isin(labels, [0, 1]).all() or np.unique(labels).size < 2:
            raise ValueError("calibration requires both classes")
        if sample_weight is None:
            sample_weight = np.ones(probabilities.size, dtype=float)
        else:
            sample_weight = np.asarray(sample_weight, dtype=float)
        if sample_weight.shape != probabilities.shape:
            raise ValueError("sample_weight must align with probabilities")
        if (
            not np.isfinite(sample_weight).all()
            or np.any(sample_weight < 0)
            or sample_weight.sum() <= 0
        ):
            raise ValueError("sample_weight must be finite, non-negative, and non-empty")
        if any(sample_weight[labels == value].sum() <= 0 for value in (0, 1)):
            raise ValueError("calibration requires positive weight for both classes")

        clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))
        slope = 1.0
        intercept = 0.0

        def objective(candidate_slope, candidate_intercept):
            scores = candidate_slope * logits + candidate_intercept
            return float(
                np.sum(
                    sample_weight
                    * (np.logaddexp(0.0, scores) - labels * scores)
                )
                + 0.5 * l2 * candidate_slope * candidate_slope
            )

        for _ in range(max_iterations):
            predicted = _sigmoid(slope * logits + intercept)
            residual = sample_weight * (predicted - labels)
            weights = sample_weight * predicted * (1.0 - predicted)

            gradient = np.asarray(
                [np.dot(residual, logits) + l2 * slope, residual.sum()]
            )
            hessian = np.asarray(
                [
                    [np.dot(weights, logits * logits) + l2, np.dot(weights, logits)],
                    [np.dot(weights, logits), weights.sum() + 1e-8],
                ]
            )
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            if not np.isfinite(step).all():
                raise ValueError("calibration failed to produce a finite update")

            current_objective = objective(slope, intercept)
            step_scale = 1.0
            accepted = False
            while step_scale >= 1e-8:
                candidate_slope = slope - step_scale * step[0]
                candidate_intercept = intercept - step_scale * step[1]
                candidate_objective = objective(candidate_slope, candidate_intercept)
                if np.isfinite(candidate_objective) and candidate_objective <= current_objective:
                    slope = candidate_slope
                    intercept = candidate_intercept
                    accepted = True
                    break
                step_scale *= 0.5
            if not accepted:
                raise ValueError("calibration failed to converge")
            if np.max(np.abs(step_scale * step)) < 1e-7:
                break

        if not np.isfinite([slope, intercept]).all():
            raise ValueError("calibration produced non-finite parameters")
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.fitted = True
        return self

    def transform(self, probabilities):
        probabilities = np.asarray(probabilities, dtype=float)
        if not self.fitted:
            return np.clip(probabilities, 0.0, 1.0)
        clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))
        return _sigmoid(self.slope * logits + self.intercept)
