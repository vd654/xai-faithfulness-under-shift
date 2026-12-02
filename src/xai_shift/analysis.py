from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr, wilcoxon


def _bootstrap_ci(values: np.ndarray, resamples: int, seed: int = 123) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        point = float(values[0]) if len(values) else float("nan")
        return point, point
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(values, size=(resamples, len(values)), replace=True), axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _paired_wilcoxon(low: pd.Series, high: pd.Series) -> dict[str, float | int]:
    paired = pd.concat([low.rename("low"), high.rename("high")], axis=1).dropna()
    paired_cells = len(paired)
    if "seed" in paired.index.names:
        # Model/method/condition cells within one seed share generated data and a
        # fitted-model family. Treating every cell as an independent replicate
        # would produce anti-conservative p-values. Average the paired endpoints
        # within each seed and use seeds as the inferential units instead.
        paired = paired.groupby(level="seed").mean()
    difference = paired["high"] - paired["low"]
    if len(paired) < 2 or np.allclose(difference, 0.0):
        statistic, p_value = 0.0, 1.0
    else:
        test = wilcoxon(difference, alternative="two-sided", method="auto")
        statistic, p_value = float(test.statistic), float(test.pvalue)
    return {
        "n": len(paired),
        "paired_cells": paired_cells,
        "inference_unit": "seed" if "seed" in low.index.names else "paired observation",
        "statistic": statistic,
        "p_value": p_value,
        "mean_difference": float(difference.mean()) if len(difference) else float("nan"),
    }


def _aggregate(explanations: pd.DataFrame, resamples: int) -> pd.DataFrame:
    keys = ["dataset", "correlation", "shift", "model", "method"]
    metrics = ["faithfulness_spearman", "deletion_aopc", "local_stability", "shift_stability_vs_id", "proxy_leakage", "true_feature_recall", "runtime_seconds"]
    rows: list[dict[str, Any]] = []
    for group_values, frame in explanations.groupby(keys, dropna=False):
        row = dict(zip(keys, group_values, strict=True))
        for metric in metrics:
            values = frame[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
            low, high = _bootstrap_ci(values, resamples)
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def _hypothesis_tests(
    predictive: pd.DataFrame,
    explanations: pd.DataFrame,
    agreements: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    tests: list[dict[str, Any]] = []
    synthetic_agreement = agreements[
        (agreements["dataset"] == "synthetic")
        & (agreements["shift"] == 0.0)
        & (agreements["method_a"] != "random")
        & (agreements["method_b"] != "random")
    ].copy()
    index = ["seed", "model", "method_a", "method_b"]
    low = synthetic_agreement[synthetic_agreement["correlation"] == synthetic_agreement["correlation"].min()].set_index(index)["agreement_spearman"]
    high = synthetic_agreement[synthetic_agreement["correlation"] == synthetic_agreement["correlation"].max()].set_index(index)["agreement_spearman"]
    tests.append({"hypothesis": "H1: agreement changes at high correlation", "contrast": "rho_max - rho_min", **_paired_wilcoxon(low, high)})

    synthetic_explanations = explanations[
        (explanations["dataset"] == "synthetic")
        & (explanations["shift"] == 0.0)
        & (explanations["method"] != "random")
    ]
    proxy_index = ["seed", "model", "method"]
    low_proxy = synthetic_explanations[
        synthetic_explanations["correlation"] == synthetic_explanations["correlation"].min()
    ].set_index(proxy_index)["proxy_leakage"]
    high_proxy = synthetic_explanations[
        synthetic_explanations["correlation"] == synthetic_explanations["correlation"].max()
    ].set_index(proxy_index)["proxy_leakage"]
    tests.append({"hypothesis": "H1b: attribution leaks to correlated proxy", "contrast": "rho_max - rho_min", **_paired_wilcoxon(low_proxy, high_proxy)})

    e = explanations[(explanations["method"] != "random")].copy()
    idx = ["dataset", "seed", "correlation", "model", "method"]
    id_faith = e[e["shift"] == e["shift"].min()].set_index(idx)["faithfulness_spearman"]
    ood_faith = e[e["shift"] == e["shift"].max()].set_index(idx)["faithfulness_spearman"]
    tests.append({"hypothesis": "H2a: faithfulness changes under shift", "contrast": "max_shift - ID", **_paired_wilcoxon(id_faith, ood_faith)})

    pidx = ["dataset", "seed", "correlation", "model"]
    id_auc = predictive[predictive["shift"] == predictive["shift"].min()].set_index(pidx)["auroc"]
    ood_auc = predictive[predictive["shift"] == predictive["shift"].max()].set_index(pidx)["auroc"]
    tests.append({"hypothesis": "H2b: predictive AUROC changes under shift", "contrast": "max_shift - ID", **_paired_wilcoxon(id_auc, ood_auc)})

    grouped = e.groupby(["dataset", "correlation", "shift", "model", "method"], as_index=False)[["faithfulness_spearman", "local_stability"]].mean()
    corr = spearmanr(grouped.local_stability, grouped.faithfulness_spearman)
    tests.append({"hypothesis": "H3a: pooled stability–faithfulness association", "contrast": "Spearman across benchmark cells", "n": len(grouped), "paired_cells": len(grouped), "inference_unit": "benchmark cells (descriptive)", "statistic": float(corr.statistic), "p_value": float("nan"), "mean_difference": float("nan")})
    cells = ["dataset", "correlation", "shift", "model"]
    winners = []
    within_cell_correlations = []
    for _, frame in grouped.groupby(cells):
        winners.append(
            frame.loc[frame["faithfulness_spearman"].idxmax(), "method"]
            == frame.loc[frame["local_stability"].idxmax(), "method"]
        )
        within_cell_correlations.append(
            spearmanr(frame["local_stability"], frame["faithfulness_spearman"]).statistic
        )
    mismatch_rate = 1.0 - float(np.mean(winners))
    tests.append({"hypothesis": "H3b: most-stable method is not automatically most faithful", "contrast": "top-method mismatch rate", "n": len(winners), "paired_cells": len(winners), "inference_unit": "benchmark cells (descriptive)", "statistic": mismatch_rate, "p_value": float("nan"), "mean_difference": float(np.mean(within_cell_correlations))})
    return pd.DataFrame(tests), {
        "h3_pooled_spearman": float(corr.statistic),
        "h3_top_method_mismatch_rate": mismatch_rate,
        "h3_mean_within_cell_spearman": float(np.mean(within_cell_correlations)),
    }


def _plots(predictive: pd.DataFrame, explanations: pd.DataFrame, figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

    def save(fig: plt.Figure, stem: str) -> None:
        for suffix in ("png", "pdf"):
            fig.savefig(
                figures / f"{stem}.{suffix}",
                dpi=300,
                bbox_inches="tight",
                facecolor="white",
            )
        plt.close(fig)

    nonrandom = explanations[explanations["method"] != "random"]
    grid = sns.relplot(
        data=nonrandom,
        kind="line",
        x="shift",
        y="faithfulness_spearman",
        hue="method",
        style="model",
        col="dataset",
        markers=True,
        errorbar=("ci", 95),
        height=4.8,
        aspect=1.05,
    )
    grid.set_axis_labels(
        "Shift strength (0 = in-distribution)",
        "Attribution–intervention Spearman",
    )
    grid.set_titles("{col_name}")
    grid.figure.suptitle("Intervention faithfulness under distribution shift", y=1.04, fontsize=16)
    save(grid.figure, "faithfulness_under_shift")

    synth = nonrandom[(nonrandom["dataset"] == "synthetic") & (nonrandom["shift"] == 0.0)]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    sns.lineplot(data=synth, x="correlation", y="proxy_leakage", hue="method", style="model", markers=True, errorbar=("ci", 95), ax=ax)
    ax.set(title="Attribution assigned to a non-causal correlated proxy", xlabel="Training correlation with causal signal", ylabel="Proxy share within signal–proxy attribution")
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
    save(fig, "correlated_proxy_leakage")

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    sns.scatterplot(data=nonrandom, x="local_stability", y="faithfulness_spearman", hue="method", style="model", s=90, ax=ax)
    ax.set(title="Stable explanations are not necessarily faithful", xlabel="Local attribution stability (Spearman)", ylabel="Intervention faithfulness (Spearman)")
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
    save(fig, "stability_vs_faithfulness")

    grid = sns.relplot(
        data=predictive,
        kind="line",
        x="shift",
        y="auroc",
        hue="model",
        col="dataset",
        markers=True,
        errorbar=("ci", 95),
        height=4.8,
        aspect=1.05,
    )
    grid.set_axis_labels("Shift strength", "AUROC")
    grid.set_titles("{col_name}")
    grid.figure.suptitle("Predictive performance under the same shifts", y=1.04, fontsize=16)
    save(grid.figure, "predictive_robustness")


def analyze(output_dir: str | Path, bootstrap_resamples: int = 2000) -> dict[str, Any]:
    output = Path(output_dir)
    predictive = pd.read_csv(output / "predictive_metrics.csv")
    explanations = pd.read_csv(output / "explanation_metrics.csv")
    agreements = pd.read_csv(output / "agreement_metrics.csv")
    aggregate = _aggregate(explanations, bootstrap_resamples)
    aggregate.to_csv(output / "aggregate_explanation_metrics.csv", index=False)
    tests, extras = _hypothesis_tests(predictive, explanations, agreements)
    tests.to_csv(output / "hypothesis_tests.csv", index=False)
    _plots(predictive, explanations, Path("figures") / output.name)

    nonrandom = explanations[explanations["method"] != "random"]
    best = nonrandom.groupby("method")["faithfulness_spearman"].mean().sort_values(ascending=False)
    method_seed_means = nonrandom.groupby(["method", "seed"])["faithfulness_spearman"].mean()
    method_intervals = {}
    for method in best.index:
        low, high = _bootstrap_ci(
            method_seed_means.loc[method].to_numpy(dtype=float), bootstrap_resamples
        )
        method_intervals[str(method)] = [low, high]
    summary = {
        "mode": output.name,
        "predictive_rows": len(predictive),
        "explanation_rows": len(explanations),
        "best_mean_faithfulness_method": str(best.index[0]),
        "best_mean_faithfulness": float(best.iloc[0]),
        "mean_faithfulness_by_method": {str(k): float(v) for k, v in best.items()},
        "faithfulness_seed_bootstrap_95ci_by_method": method_intervals,
        "mean_auroc": float(predictive.auroc.mean()),
        "minimum_auroc": float(predictive.auroc.min()),
        **extras,
    }
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary

