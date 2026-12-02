# Beyond Explanations: Do XAI Methods Reveal What Models Actually Use?

## Abstract

Feature attribution is often read as evidence of what a predictor “uses,” although
method agreement, stability, and behavioral faithfulness are distinct properties.
We evaluated Monte Carlo interventional SHAP, continuous LIME, and numerical
Integrated Gradients (IG) across logistic regression, random forests, and MLPs.
The controlled benchmark varied a causal-signal/proxy correlation (0, 0.5, 0.9),
applied paired distribution shifts, and added the public Wisconsin Diagnostic
Breast Cancer dataset. Across three seeds and 108 non-random method-condition
aggregates, IG had the highest overall intervention-faithfulness mean (0.848, 95%
seed-bootstrap CI [0.832, 0.859]), but rankings depended strongly on the model.
High correlation increased attribution to a structurally irrelevant proxy by
0.059 in all three seed aggregates (seed-level paired Wilcoxon p=0.25) without
changing mean inter-method agreement. Maximum shift reduced AUROC by 0.0080 in
all three seed aggregates (p=0.25) but did not reduce the chosen
intervention-faithfulness metric (Δ=+0.0009, p=0.75). Stability was positively
associated with faithfulness in pooled data, yet the most stable and most faithful
methods differed in 77.8% of matched cells. The evidence supports protocol-specific,
model-conditional reporting rather than treating a visually stable attribution as
ground truth.

## 1. Introduction

SHAP, LIME, and IG answer related but non-identical questions. Their output also
depends on baselines, perturbation distributions, local kernels, and model geometry.
Correlation is especially problematic: an attribution may describe genuine learned
proxy reliance while failing to recover the structural feature that generated the
label. Distribution shifts add a second ambiguity because both the model's response
surface and the evaluation distribution change.

This study separates four claims:

1. methods rank features similarly;
2. an explanation is stable under small input changes;
3. its ranking agrees with measured interventions on the fitted predictor; and
4. it recovers features in the synthetic data-generating equation.

Only the third is called *model-level intervention faithfulness*. None licenses a
claim about causal effects in patients or other real-world systems.

## 2. Related work and research gap

OpenXAI standardized multi-metric attribution benchmarking across methods and
datasets. Bilodeau et al. showed that desirable axioms such as completeness and
linearity do not guarantee inference of model behavior. Recent work has proposed
necessity/sufficiency perturbation tests and has distinguished model fidelity from
data fidelity. This repository contributes a compact factorial extension: the same
latent test cases are followed through controlled correlation reversal and covariate
shift, with method agreement and directly measured interventions reported side by
side.

This is an experimental extension, not a claim of a novel attribution algorithm or
state-of-the-art benchmark.

## 3. Research questions and hypotheses

- **H1:** Increasing correlation between a structural signal and an irrelevant proxy
  changes inter-method ranking agreement and increases proxy attribution.
- **H2:** Maximum distribution shift reduces intervention faithfulness even if
  predictive performance changes only slightly.
- **H3:** the most locally stable method is not automatically the most faithful under
  direct intervention.

The design was fixed in `docs/experiment_design.md` before the full run.

## 4. Methodology

### Data

The synthetic binary outcome uses eight standardized Gaussian variables. The known
score is

`1.35*x0 + 1.10*sin(x2) + 0.80*x3*x4 - 0.55*x5 + noise`.

`x1` is correlated with `x0` during training but never enters this equation. At
maximum shift its correlation is reversed and the mean of `x2` changes while the
label equation remains fixed. Each seed uses 2,000/600/800 train/validation/test
cases. The real-data robustness check uses a stratified split of scikit-learn's
packaged Wisconsin dataset and a fixed simulated measurement drift.

### Models and selection

Logistic regression, a 180-tree random forest, and a 32–16 MLP are compared.
Regularization or tree depth is selected only on validation AUROC. Test labels do
not affect selection, explanation generation, or perturbations.

### Attribution methods

- **SHAP:** interventional Monte Carlo Shapley values with 32 permutation paths and
  empirical training backgrounds.
- **LIME:** 256 continuous local perturbations, exponential distance weighting, and
  a weighted ridge surrogate.
- **Integrated Gradients:** 20 path points with symmetric numerical gradients from
  the standardized training mean. Numerical IG makes the same interface available
  for all models but is sensitive to piecewise-constant trees.
- **Random:** negative-control rankings, excluded from method-comparison claims.

Thirty paired cases are explained per cell.

### Outcomes and inference

For every case and feature, the benchmark measures
`|f(x) − f(x with x_j set to its training mean)|`. The primary metric is the
Spearman rank correlation between this vector and absolute attributions. Supporting
metrics are top-3 deletion AOPC, local perturbation stability, paired shift
stability, synthetic true-feature recall, proxy leakage, runtime, and AUROC.

Paired endpoint differences are averaged across model/method/condition cells within
each seed before two-sided Wilcoxon tests are applied. Seed-level bootstrap intervals
use 2,000 resamples. With three independent seeds, p-values are low-resolution and
exploratory: the smallest attainable non-zero two-sided exact p-value is 0.25.
Benchmark-cell summaries are descriptive rather than independent replication.

## 5. Results

### Overall and model-conditional faithfulness

| Model | IG | LIME | SHAP |
|---|---:|---:|---:|
| Logistic regression | **0.996** | 0.871 | 0.913 |
| MLP | 0.810 | **0.820** | 0.693 |
| Random forest | **0.736** | 0.635 | 0.689 |

IG's overall lead is driven in part by its near-exact behavior on linear logistic
models. LIME narrowly led on MLPs. Although numerical IG remained strongest by the
chosen rank metric on forests, its mean local stability fell to 0.882, compared with
0.944 for LIME and 0.951 for SHAP. The model family therefore changes both ranking
and failure mode.

### H1 — correlated features

Mean pairwise method agreement did not change detectably between ρ=0 and ρ=0.9
(Δ=+0.0031 across 27 paired cells; n=3 seed aggregates, p=1.000); the agreement
part of H1 was not supported. However, attribution assigned to the irrelevant proxy
rose by 0.0591 share in every seed aggregate (n=3, p=0.250). At ρ=0.9, mean proxy
shares were 0.156 for IG, 0.158 for LIME, and 0.133
for SHAP, versus 0.104, 0.107, and 0.059 at ρ=0. This provides consistent
descriptive evidence for the leakage component and demonstrates why agreement
cannot serve as structural ground truth.

![Correlated proxy leakage](../figures/full/correlated_proxy_leakage.png)

### H2 — distribution shift

The strongest shift caused a small AUROC decline of 0.0080 across 36 paired
model/data/correlation cells; all three seed aggregates declined, but the
seed-level test is necessarily low-powered (n=3, p=0.250). Contrary to H2, primary
faithfulness did not fall (Δ=+0.00088 across 108 cells; n=3 seeds, p=0.750).
Rankings themselves did
move: at maximum shift, mean paired shift-stability on synthetic data was 0.861 for
IG, 0.849 for LIME, and 0.887 for SHAP. Thus explanations changed, but their rank
agreement with contemporaneous interventions was preserved. H2 is not supported
under this shift protocol and metric.

![Predictive robustness](../figures/full/predictive_robustness.png)

### H3 — stability is not sufficient

Across all 108 condition means, local stability and intervention faithfulness were
positively associated (descriptive ρ=0.681). This pooled result alone would be
misleading for method choice. Within each of the 36 model/data/correlation/shift
cells, the mean three-method rank association was −0.028, and the most stable method
was not the most faithful in 28 cells (77.8%). Within this benchmark grid, H3 is
supported descriptively: stability is useful diagnostic evidence but not a
sufficient selection criterion.

![Stability and faithfulness](../figures/full/stability_vs_faithfulness.png)

## 6. Failure analysis and ablations

- **Reference dependence:** mean replacement is transparent and comparable, but can
  create low-density inputs when features are correlated. Conditional replacement
  is a necessary follow-up ablation.
- **Tree gradients:** finite-difference IG changes abruptly when a path crosses a
  tree boundary and can be locally flat otherwise. Its lower forest stability is an
  observed limitation of this cross-model implementation.
- **SHAP estimand:** interventional SHAP deliberately breaks dependence. Conditional
  SHAP would allocate correlated information differently and answer another question.
- **Shift sensitivity:** the shift was strong enough to reverse a proxy correlation,
  but primary faithfulness remained stable. A broader family of concept and subgroup
  shifts is needed before generalizing the negative H2 result.
- **Real data:** the Wisconsin task has only 569 historical cases and no verified
  causal feature ground truth. Its shifted results are robustness checks, not medical
  evidence.

## 7. Discussion

The strongest result is not a universal winner. Rather, three common shortcuts fail:
method agreement did not expose increased proxy reliance; predictive degradation did
not imply lower intervention faithfulness; and pooled stability did not identify the
best method inside a condition. Explanations should therefore be reported with their
estimand, reference distribution, model family, intervention protocol, and uncertainty.

The study also yielded important negative evidence. H1's agreement component and H2
were not supported. Keeping these results constrains follow-up work more usefully than
optimizing the benchmark for a dramatic ranking.

## 8. Reproducibility

The executed configuration is `configs/full.yaml`; environment metadata are stored
in `results/full/run_metadata.json`. Raw data rows, aggregates, and tests are committed
under `results/full/`. `make test` runs deterministic unit and artifact-integrity
checks, `make smoke` verifies the entire fast pipeline, and `make full` regenerates
this report's evidence. The measured
run used Python 3.12 on CPU. Exact package constraints are in `pyproject.toml`.

## 9. Conclusion and future work

Attribution methods can agree with controlled changes to a fitted model, especially
for smooth linear predictors, but that success is conditional. Correlation increased
proxy attribution even without reducing inter-method agreement, and stability was a
poor within-condition method selector. Next steps are: (1) conditional versus
interventional reference distributions; (2) shifts that preserve AUROC by construction
while altering model reliance; and (3) hierarchical uncertainty across datasets,
training seeds, explainer seeds, and intervention magnitudes.

This remains a research pilot. Three seeds cannot support precise population-level
claims, and the post-run correction from cell-level to seed-level inference is
documented in `docs/statistical_scope.md` rather than hidden.

## References

See `README.md` for linked primary references and `references.bib` for machine-readable
citations.

