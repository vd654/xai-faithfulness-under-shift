# Statistical scope and inference-unit correction

## Why the correction was necessary

The full factorial benchmark contains many model, method, correlation, shift, and
dataset cells, but those cells reuse data generated from the same three training
seeds. They are useful repeated conditions, not independent samples from a target
population. Treating every cell as independent produces p-values that are too small.

Version 0.2 therefore computes each paired endpoint difference at the cell level,
averages those differences within each seed, and applies the Wilcoxon signed-rank
test to the three seed aggregates. The reported mean effects are unchanged because
the design is balanced. The effective inferential sample size is `n=3`.

## Consequences

- H1 agreement: Δ=+0.0031, seed-level p=1.000.
- H1b proxy leakage: Δ=+0.0591; all three seed contrasts are positive, p=0.250.
- H2 faithfulness: Δ=+0.00088, p=0.750.
- H2 predictive AUROC: Δ=−0.00802; all three seed contrasts are negative, p=0.250.
- H3's pooled correlation and 28/36 winner mismatch remain descriptive summaries
  of this benchmark grid; no independent-cell p-value is attached.

With three seeds, 0.25 is the smallest attainable non-zero two-sided exact Wilcoxon
p-value. This benchmark can identify reproducible patterns and failure cases, but a
confirmatory study needs substantially more independent training and explainer seeds,
additional datasets, and preferably hierarchical resampling or mixed-effects models.

## Audit trail

The raw predictions and explanation metrics did not change. The original cell-level
analysis is preserved in the first public baseline commit. Version 0.2 changes only
aggregation for inference, documentation, tests, and regenerated summary artifacts.
