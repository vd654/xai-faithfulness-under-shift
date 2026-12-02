from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score

from .data import DatasetBundle, make_breast_cancer, make_synthetic
from .explainers import explain
from .metrics import attribution_metrics, pairwise_agreements, stability_score
from .models import fit_with_validation
from .utils import environment_metadata, set_seed, write_json

LOGGER = logging.getLogger(__name__)


def _dataset(config: dict[str, Any], name: str, seed: int, rho: float) -> DatasetBundle:
    shifts = [float(x) for x in config["shift_strengths"]]
    if name == "synthetic":
        return make_synthetic(
            seed,
            rho,
            shifts,
            int(config["n_train"]),
            int(config["n_val"]),
            int(config["n_test"]),
        )
    if name == "breast_cancer":
        return make_breast_cancer(seed, shifts)
    raise ValueError(f"Unknown dataset: {name}")


def _predictive_row(
    dataset: str,
    seed: int,
    rho: float,
    shift: float,
    model_name: str,
    y: np.ndarray,
    probabilities: np.ndarray,
    validation_auroc: float,
    training_seconds: float,
    selected_params: dict[str, object],
) -> dict[str, object]:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "dataset": dataset,
        "seed": seed,
        "correlation": rho,
        "shift": shift,
        "model": model_name,
        "accuracy": accuracy_score(y, predictions),
        "f1": f1_score(y, predictions),
        "auroc": roc_auc_score(y, probabilities),
        "brier": brier_score_loss(y, probabilities),
        "validation_auroc": validation_auroc,
        "training_seconds": training_seconds,
        "selected_params": str(selected_params),
    }


def _run_bundle(
    config: dict[str, Any],
    bundle: DatasetBundle,
    seed: int,
    rho: float,
    predictive_rows: list[dict[str, object]],
    explanation_rows: list[dict[str, object]],
    agreement_rows: list[dict[str, object]],
) -> None:
    rng = np.random.default_rng(seed + int(rho * 1000) + 71)
    n_explain = min(int(config["n_explain"]), min(len(x[0]) for x in bundle.tests.values()))
    indices = rng.choice(min(len(x[0]) for x in bundle.tests.values()), n_explain, replace=False)
    background_size = min(80, len(bundle.X_train))
    background = bundle.X_train[
        rng.choice(len(bundle.X_train), background_size, replace=False)
    ]

    for model_offset, model_name in enumerate(config["models"]):
        LOGGER.info(
            "dataset=%s seed=%s rho=%.2f model=%s",
            bundle.name,
            seed,
            rho,
            model_name,
        )
        fitted = fit_with_validation(
            model_name,
            bundle.X_train,
            bundle.y_train,
            bundle.X_val,
            bundle.y_val,
            seed,
        )
        attrs_by_shift: dict[float, dict[str, np.ndarray]] = {}
        row_by_shift_method: dict[tuple[float, str], dict[str, object]] = {}
        for shift, (X_test, y_test) in sorted(bundle.tests.items()):
            probabilities = fitted.predict_proba(X_test)
            predictive_rows.append(
                _predictive_row(
                    bundle.name,
                    seed,
                    rho,
                    shift,
                    model_name,
                    y_test,
                    probabilities,
                    fitted.validation_auroc,
                    fitted.training_seconds,
                    fitted.selected_params,
                )
            )
            X_eval = X_test[indices]
            local_rng = np.random.default_rng(seed + model_offset * 97 + int(shift * 101))
            X_perturbed = X_eval + local_rng.normal(0.0, 0.05, size=X_eval.shape)
            attrs_by_shift[shift] = {}
            for method_offset, method in enumerate(config["methods"]):
                explainer_seed = seed * 1009 + model_offset * 101 + method_offset * 17
                result = explain(
                    method,
                    fitted.predict_proba,
                    X_eval,
                    background,
                    bundle.baseline,
                    config,
                    explainer_seed,
                )
                perturbed_seed = explainer_seed if method != "random" else explainer_seed + 1
                perturbed = explain(
                    method,
                    fitted.predict_proba,
                    X_perturbed,
                    background,
                    bundle.baseline,
                    config,
                    perturbed_seed,
                )
                values = result.values
                attrs_by_shift[shift][method] = values
                metrics = attribution_metrics(
                    fitted.predict_proba,
                    X_eval,
                    values,
                    bundle.baseline,
                    bundle.true_features,
                )
                row: dict[str, object] = {
                    "dataset": bundle.name,
                    "seed": seed,
                    "correlation": rho,
                    "shift": shift,
                    "model": model_name,
                    "method": method,
                    **metrics,
                    "local_stability": stability_score(values, perturbed.values),
                    "shift_stability_vs_id": np.nan,
                    "runtime_seconds": result.runtime_seconds,
                    "n_explained": n_explain,
                }
                explanation_rows.append(row)
                row_by_shift_method[(shift, method)] = row

            for (left, right), score in pairwise_agreements(attrs_by_shift[shift]).items():
                agreement_rows.append(
                    {
                        "dataset": bundle.name,
                        "seed": seed,
                        "correlation": rho,
                        "shift": shift,
                        "model": model_name,
                        "method_a": left,
                        "method_b": right,
                        "agreement_spearman": score,
                    }
                )

        reference_shift = min(attrs_by_shift)
        for shift, method_values in attrs_by_shift.items():
            for method, values in method_values.items():
                score = stability_score(attrs_by_shift[reference_shift][method], values)
                row_by_shift_method[(shift, method)]["shift_stability_vs_id"] = score


def run_experiment(config: dict[str, Any]) -> Path:
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(int(config["seeds"][0]))
    write_json({"config": config, "environment": environment_metadata()}, output_dir / "run_metadata.json")
    predictive_rows: list[dict[str, object]] = []
    explanation_rows: list[dict[str, object]] = []
    agreement_rows: list[dict[str, object]] = []

    for seed in config["seeds"]:
        for dataset_name in config["datasets"]:
            correlations = config["correlations"] if dataset_name == "synthetic" else [0.0]
            for rho in correlations:
                bundle = _dataset(config, dataset_name, int(seed), float(rho))
                _run_bundle(
                    config,
                    bundle,
                    int(seed),
                    float(rho),
                    predictive_rows,
                    explanation_rows,
                    agreement_rows,
                )

    pd.DataFrame(predictive_rows).to_csv(output_dir / "predictive_metrics.csv", index=False)
    pd.DataFrame(explanation_rows).to_csv(output_dir / "explanation_metrics.csv", index=False)
    pd.DataFrame(agreement_rows).to_csv(output_dir / "agreement_metrics.csv", index=False)
    LOGGER.info("Raw results written to %s", output_dir)
    return output_dir

