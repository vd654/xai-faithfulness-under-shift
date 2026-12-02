import numpy as np

from xai_shift.metrics import attribution_metrics, safe_spearman, stability_score


def probability(X):
    return 1.0 / (1.0 + np.exp(-(2.0 * X[:, 0] + 0.2 * X[:, 1])))


def test_safe_spearman_handles_constant_vector():
    assert safe_spearman(np.ones(3), np.arange(3)) == 0.0


def test_correct_ranking_has_high_intervention_faithfulness():
    X = np.array([[1.0, 1.0], [-1.0, 1.0], [0.7, -0.2]])
    attrs = np.column_stack([2.0 * X[:, 0], 0.2 * X[:, 1]])
    result = attribution_metrics(probability, X, attrs, np.zeros(2), (0, 1))
    assert result["faithfulness_spearman"] > 0.5


def test_stability_identity_is_one():
    attrs = np.array([[1.0, 0.5, 0.1], [0.2, 0.9, 0.4]])
    assert stability_score(attrs, attrs) == 1.0

