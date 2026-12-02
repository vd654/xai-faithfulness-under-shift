# Data card

## Controlled synthetic benchmark

Eight standardized Gaussian inputs are generated. `correlated_proxy` is coupled
to `signal` with configurable Pearson correlation but is absent from the label
equation. The binary score is

`1.35*signal + 1.10*sin(nonlinear) + 0.80*interaction_a*interaction_b - 0.55*negative_signal + noise`.

The full run contains 2,000 training, 600 validation, and 800 paired test cases
per seed/correlation. Data are generated locally; no person-level information is
present.

## Wisconsin Diagnostic Breast Cancer

The repository uses scikit-learn's packaged copy of the public UCI dataset
(569 cases, 30 numeric features). A stratified 56.25%/18.75%/25% split is made
per seed. The simulated shift adds calibrated measurement offset and noise to
standardized test features while labels remain fixed. This is a robustness test,
not a clinically validated deployment scenario. The dataset is small, historical,
and unsuitable for clinical claims.

