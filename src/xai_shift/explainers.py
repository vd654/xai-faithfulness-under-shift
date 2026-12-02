from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.linear_model import Ridge

PredictFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class AttributionResult:
    values: np.ndarray
    runtime_seconds: float


def permutation_shap(
    predict: PredictFn,
    X: np.ndarray,
    background: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Monte Carlo interventional Shapley values with empirical backgrounds."""
    n, d = X.shape
    values = np.zeros((n, d), dtype=float)
    for row_index, x in enumerate(X):
        # Build every coalition path first, then make one batched model call. This
        # is algebraically identical to the sequential estimator and makes tree
        # ensembles practical in the full benchmark.
        paths = np.empty((permutations, d + 1, d), dtype=float)
        orders = np.empty((permutations, d), dtype=int)
        for permutation in range(permutations):
            state = background[rng.integers(0, len(background))].copy()
            order = rng.permutation(d)
            orders[permutation] = order
            paths[permutation, 0] = state
            for step, feature in enumerate(order, start=1):
                state = state.copy()
                state[feature] = x[feature]
                paths[permutation, step] = state
        predictions = predict(paths.reshape(-1, d)).reshape(permutations, d + 1)
        marginal = np.diff(predictions, axis=1)
        for permutation in range(permutations):
            values[row_index, orders[permutation]] += marginal[permutation]
    return values / max(permutations, 1)


def lime_attributions(
    predict: PredictFn,
    X: np.ndarray,
    baseline: np.ndarray,
    samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Continuous LIME with a weighted local ridge surrogate."""
    n, d = X.shape
    output = np.zeros((n, d), dtype=float)
    kernel_width = np.sqrt(d) * 0.75
    for i, x in enumerate(X):
        perturbations = x + rng.normal(0.0, 0.55, size=(samples, d))
        perturbations[0] = x
        scaled_distance = np.linalg.norm(perturbations - x, axis=1)
        weights = np.exp(-(scaled_distance**2) / (kernel_width**2))
        local = Ridge(alpha=1.0).fit(
            perturbations, predict(perturbations), sample_weight=weights
        )
        output[i] = local.coef_ * (x - baseline)
    return output


def integrated_gradients(
    predict: PredictFn,
    X: np.ndarray,
    baseline: np.ndarray,
    steps: int,
    finite_difference: float = 0.02,
) -> np.ndarray:
    """Model-agnostic numerical IG; reveals zero-gradient failure on trees."""
    n, d = X.shape
    output = np.zeros_like(X, dtype=float)
    alphas = np.linspace(0.0, 1.0, steps + 1)[1:]
    for i, x in enumerate(X):
        gradients = np.zeros((steps, d), dtype=float)
        path = baseline[None, :] + alphas[:, None] * (x - baseline)[None, :]
        for feature in range(d):
            plus = path.copy()
            minus = path.copy()
            plus[:, feature] += finite_difference
            minus[:, feature] -= finite_difference
            gradients[:, feature] = (
                predict(plus) - predict(minus)
            ) / (2.0 * finite_difference)
        output[i] = (x - baseline) * gradients.mean(axis=0)
    return output


def explain(
    method: str,
    predict: PredictFn,
    X: np.ndarray,
    background: np.ndarray,
    baseline: np.ndarray,
    config: dict,
    seed: int,
) -> AttributionResult:
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    if method == "shap":
        values = permutation_shap(
            predict, X, background, int(config["shap_permutations"]), rng
        )
    elif method == "lime":
        values = lime_attributions(
            predict, X, baseline, int(config["lime_samples"]), rng
        )
    elif method == "integrated_gradients":
        values = integrated_gradients(
            predict, X, baseline, int(config["ig_steps"])
        )
    elif method == "random":
        values = rng.normal(size=X.shape)
    else:
        raise ValueError(f"Unknown explanation method: {method}")
    return AttributionResult(values, time.perf_counter() - started)

