from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np
from scipy.stats import rankdata

PredictFn = Callable[[np.ndarray], np.ndarray]


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return 0.0
    ar = rankdata(a)
    br = rankdata(b)
    value = np.corrcoef(ar, br)[0, 1]
    return float(value) if np.isfinite(value) else 0.0


def intervention_effects(
    predict: PredictFn, X: np.ndarray, baseline: np.ndarray
) -> np.ndarray:
    original = predict(X)
    effects = np.zeros_like(X, dtype=float)
    for feature in range(X.shape[1]):
        intervened = X.copy()
        intervened[:, feature] = baseline[feature]
        effects[:, feature] = np.abs(original - predict(intervened))
    return effects


def attribution_metrics(
    predict: PredictFn,
    X: np.ndarray,
    attributions: np.ndarray,
    baseline: np.ndarray,
    true_features: tuple[int, ...] | None,
) -> dict[str, float]:
    effects = intervention_effects(predict, X, baseline)
    faithfulness = [
        safe_spearman(np.abs(attr), effect)
        for attr, effect in zip(attributions, effects, strict=True)
    ]
    predicted = predict(X)
    direction = np.where(predicted >= 0.5, 1.0, -1.0)
    original_confidence = np.where(predicted >= 0.5, predicted, 1.0 - predicted)
    aopc_rows: list[float] = []
    for i, (x, attr) in enumerate(zip(X, attributions, strict=True)):
        order = np.argsort(-np.abs(attr))[: min(3, X.shape[1])]
        drops: list[float] = []
        modified = x.copy()
        for feature in order:
            modified[feature] = baseline[feature]
            probability = float(predict(modified[None, :])[0])
            confidence = probability if direction[i] > 0 else 1.0 - probability
            drops.append(float(original_confidence[i] - confidence))
        aopc_rows.append(float(np.mean(drops)))
    result = {
        "faithfulness_spearman": float(np.mean(faithfulness)),
        "faithfulness_median": float(np.median(faithfulness)),
        "deletion_aopc": float(np.mean(aopc_rows)),
        "effect_mass": float(np.mean(np.sum(effects, axis=1))),
    }
    if X.shape[1] > 1:
        denom = np.abs(attributions[:, 0]) + np.abs(attributions[:, 1]) + 1e-12
        result["proxy_leakage"] = float(np.mean(np.abs(attributions[:, 1]) / denom))
    else:
        result["proxy_leakage"] = float("nan")
    if true_features is not None:
        k = len(true_features)
        recalls = []
        truth = set(true_features)
        for attr in attributions:
            selected = set(np.argsort(-np.abs(attr))[:k].tolist())
            recalls.append(len(selected & truth) / k)
        result["true_feature_recall"] = float(np.mean(recalls))
    else:
        result["true_feature_recall"] = float("nan")
    return result


def stability_score(a: np.ndarray, b: np.ndarray) -> float:
    scores = [
        safe_spearman(np.abs(left), np.abs(right))
        for left, right in zip(a, b, strict=True)
    ]
    return float(np.mean(scores))


def pairwise_agreements(
    attributions: dict[str, np.ndarray]
) -> dict[tuple[str, str], float]:
    output: dict[tuple[str, str], float] = {}
    for left, right in combinations(sorted(attributions), 2):
        scores = [
            safe_spearman(np.abs(a), np.abs(b))
            for a, b in zip(attributions[left], attributions[right], strict=True)
        ]
        output[(left, right)] = float(np.mean(scores))
    return output
