from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier


@dataclass
class FittedModel:
    name: str
    estimator: ClassifierMixin
    selected_params: dict[str, object]
    validation_auroc: float
    training_seconds: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]


def _candidates(name: str, seed: int) -> list[ClassifierMixin]:
    if name == "logistic":
        return [
            LogisticRegression(C=c, max_iter=1000, random_state=seed)
            for c in (0.1, 1.0, 10.0)
        ]
    if name == "random_forest":
        return [
            RandomForestClassifier(
                n_estimators=180,
                max_depth=depth,
                min_samples_leaf=2,
                n_jobs=1,
                random_state=seed,
            )
            for depth in (4, None)
        ]
    if name == "mlp":
        return [
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                alpha=alpha,
                learning_rate_init=0.003,
                max_iter=350,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=seed,
            )
            for alpha in (1e-4, 1e-2)
        ]
    raise ValueError(f"Unknown model: {name}")


def fit_with_validation(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> FittedModel:
    """Select only on validation AUROC; the independent test remains untouched."""
    started = time.perf_counter()
    best: tuple[float, ClassifierMixin] | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for estimator in _candidates(name, seed):
            estimator.fit(X_train, y_train)
            score = roc_auc_score(y_val, estimator.predict_proba(X_val)[:, 1])
            if best is None or score > best[0]:
                best = (float(score), estimator)
    assert best is not None
    elapsed = time.perf_counter() - started
    params = {
        key: value
        for key, value in best[1].get_params().items()
        if key in {"C", "max_depth", "min_samples_leaf", "alpha", "hidden_layer_sizes"}
    }
    return FittedModel(name, best[1], params, best[0], elapsed)

