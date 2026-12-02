import numpy as np

from xai_shift.explainers import integrated_gradients, lime_attributions, permutation_shap


def linear_probability(X):
    return 0.5 + 0.1 * X[:, 0] - 0.05 * X[:, 1]


def test_integrated_gradients_recovers_linear_contributions():
    X = np.array([[1.0, 2.0]])
    values = integrated_gradients(linear_probability, X, np.zeros(2), steps=10)
    assert np.allclose(values, [[0.1, -0.1]], atol=1e-6)


def test_permutation_shap_is_locally_complete_for_linear_model():
    X = np.array([[1.0, 2.0]])
    background = np.zeros((4, 2))
    values = permutation_shap(linear_probability, X, background, 20, np.random.default_rng(1))
    expected_delta = linear_probability(X)[0] - linear_probability(background[:1])[0]
    assert np.isclose(values.sum(), expected_delta, atol=1e-8)


def test_lime_returns_finite_feature_attributions():
    X = np.array([[1.0, 2.0], [-1.0, 0.5]])
    values = lime_attributions(linear_probability, X, np.zeros(2), 200, np.random.default_rng(2))
    assert values.shape == X.shape
    assert np.isfinite(values).all()

