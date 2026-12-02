import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "full"


def test_committed_full_results_match_summary():
    predictive = pd.read_csv(FULL / "predictive_metrics.csv")
    explanations = pd.read_csv(FULL / "explanation_metrics.csv")
    summary = json.loads((FULL / "summary.json").read_text(encoding="utf-8"))

    assert len(predictive) == summary["predictive_rows"] == 108
    assert len(explanations) == summary["explanation_rows"] == 432
    assert set(explanations["method"]) == {
        "integrated_gradients",
        "lime",
        "random",
        "shap",
    }
    means = (
        explanations[explanations["method"] != "random"]
        .groupby("method")["faithfulness_spearman"]
        .mean()
    )
    for method, expected in summary["mean_faithfulness_by_method"].items():
        assert np.isclose(means[method], expected)


def test_evidence_figures_exist_in_raster_and_vector_formats():
    figure_dir = ROOT / "figures" / "full"
    stems = {
        "correlated_proxy_leakage",
        "faithfulness_under_shift",
        "predictive_robustness",
        "stability_vs_faithfulness",
    }
    for stem in stems:
        assert (figure_dir / f"{stem}.png").stat().st_size > 10_000
        assert (figure_dir / f"{stem}.pdf").stat().st_size > 1_000
