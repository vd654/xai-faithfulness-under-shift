import numpy as np

from xai_shift.data import make_breast_cancer, make_synthetic


def test_synthetic_is_deterministic_and_has_expected_shapes():
    a = make_synthetic(7, 0.9, [0.0, 1.0], 100, 40, 50)
    b = make_synthetic(7, 0.9, [0.0, 1.0], 100, 40, 50)
    assert a.X_train.shape == (100, 8)
    assert a.X_val.shape == (40, 8)
    assert np.array_equal(a.X_train, b.X_train)
    assert set(a.tests) == {0.0, 1.0}


def test_correlation_stressor_reverses_proxy_relationship():
    bundle = make_synthetic(11, 0.9, [0.0, 1.0], 1000, 200, 1000)
    id_corr = np.corrcoef(bundle.tests[0.0][0][:, 0], bundle.tests[0.0][0][:, 1])[0, 1]
    ood_corr = np.corrcoef(bundle.tests[1.0][0][:, 0], bundle.tests[1.0][0][:, 1])[0, 1]
    assert id_corr > 0.75
    assert ood_corr < -0.35


def test_public_dataset_is_available_offline():
    bundle = make_breast_cancer(3, [0.0, 0.5])
    assert bundle.X_train.shape[1] == 30
    assert len(bundle.feature_names) == 30
    assert bundle.true_features is None

