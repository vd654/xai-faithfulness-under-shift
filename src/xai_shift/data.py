from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class DatasetBundle:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    tests: dict[float, tuple[np.ndarray, np.ndarray]]
    feature_names: list[str]
    true_features: tuple[int, ...] | None
    baseline: np.ndarray


def _synthetic_score(X: np.ndarray) -> np.ndarray:
    """Known structural score; feature 1 is deliberately only a proxy."""
    return (
        1.35 * X[:, 0]
        + 1.10 * np.sin(X[:, 2])
        + 0.80 * X[:, 3] * X[:, 4]
        - 0.55 * X[:, 5]
    )


def _labels(X: np.ndarray, noise: np.ndarray) -> np.ndarray:
    return (_synthetic_score(X) + 0.45 * noise > 0.0).astype(int)


def _synthetic_matrix(
    base: np.ndarray, proxy_noise: np.ndarray, rho: float, shift: float = 0.0
) -> np.ndarray:
    X = base.copy()
    # Vary correlation without changing the structural outcome equation.
    X[:, 1] = rho * X[:, 0] + np.sqrt(max(1.0 - rho**2, 0.0)) * proxy_noise
    # A smooth covariate shift in a causal feature plus a nuisance scale shift.
    X[:, 2] += 0.40 * shift
    X[:, 6] *= 1.0 + 0.35 * shift
    return X


def make_synthetic(
    seed: int,
    rho: float,
    shift_strengths: list[float],
    n_train: int,
    n_val: int,
    n_test: int,
) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    total = n_train + n_val
    base_train = rng.normal(size=(total, 8))
    proxy_train = rng.normal(size=total)
    label_noise_train = rng.normal(size=total)
    X_all = _synthetic_matrix(base_train, proxy_train, rho)
    y_all = _labels(X_all, label_noise_train)

    base_test = rng.normal(size=(n_test, 8))
    proxy_test = rng.normal(size=n_test)
    label_noise_test = rng.normal(size=n_test)
    scaler = StandardScaler().fit(X_all[:n_train])
    X_train = scaler.transform(X_all[:n_train])
    X_val = scaler.transform(X_all[n_train:])

    tests: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for strength in shift_strengths:
        # Correlation reversal is the main OOD stressor at strength 1.
        target_rho = rho * (1.0 - 1.6 * strength)
        X_raw = _synthetic_matrix(base_test, proxy_test, target_rho, strength)
        y = _labels(X_raw, label_noise_test)
        tests[float(strength)] = (scaler.transform(X_raw), y)

    return DatasetBundle(
        name="synthetic",
        X_train=X_train,
        y_train=y_all[:n_train],
        X_val=X_val,
        y_val=y_all[n_train:],
        tests=tests,
        feature_names=["signal", "correlated_proxy", "nonlinear", "interaction_a", "interaction_b", "negative_signal", "shifted_noise", "noise"],
        true_features=(0, 2, 3, 4, 5),
        baseline=np.zeros(8),
    )


def make_breast_cancer(seed: int, shift_strengths: list[float]) -> DatasetBundle:
    dataset = load_breast_cancer()
    X_temp, X_test, y_temp, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.25,
        stratify=dataset.target,
        random_state=seed,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.25,
        stratify=y_temp,
        random_state=seed + 1,
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    rng = np.random.default_rng(seed + 5000)
    fixed_noise = rng.normal(size=X_test_s.shape)
    tests: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for strength in shift_strengths:
        shifted = X_test_s.copy()
        # Simulated measurement drift; labels stay fixed and are never tuned on.
        shifted[:, :5] += 0.20 * strength
        shifted += 0.06 * strength * fixed_noise
        tests[float(strength)] = (shifted, y_test.copy())
    return DatasetBundle(
        name="breast_cancer",
        X_train=X_train_s,
        y_train=y_train,
        X_val=X_val_s,
        y_val=y_val,
        tests=tests,
        feature_names=list(dataset.feature_names),
        true_features=None,
        baseline=np.zeros(X_train_s.shape[1]),
    )
