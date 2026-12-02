# Beyond Explanations: Do XAI Methods Reveal What Models Actually Use?

[![CI](https://github.com/vd654/xai-faithfulness-under-shift/actions/workflows/ci.yml/badge.svg)](https://github.com/vd654/xai-faithfulness-under-shift/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository is a controlled, reproducible study of feature-attribution
faithfulness under correlated inputs, covariate shift, and direct model-level
interventions. It compares Monte Carlo SHAP, LIME, and numerical Integrated
Gradients across logistic regression, random forests, and multilayer perceptrons.

> **Status:** research-grade pilot; the full benchmark was executed on 1 December
> 2026. All numbers
> below are computed from the committed raw CSV outputs (3 seeds; 108 predictive
> and 432 explanation rows). Planned quantities are never presented as results,
> and the three-seed design is not presented as population-level confirmation.

## Research question

How faithfully and stably do feature attribution methods reflect what a trained
model actually responds to when features are correlated or the input distribution
changes?

The operational ground truth is deliberately narrow: for every explained input,
the benchmark measures the trained model's output change after replacing one
feature at a time with its training reference value. This supports conclusions
about *model behavior*, not real-world causal effects.

## Design at a glance

| Component | Full benchmark |
|---|---|
| Data | Controlled 8-feature generator + Wisconsin breast cancer |
| Models | Logistic regression, random forest, 2-layer MLP |
| XAI | SHAP, LIME, Integrated Gradients, random negative control |
| Stressors | 3 correlation levels × 3 shift levels × 3 seeds |
| Main outcome | Spearman agreement with measured single-feature interventions |
| Supporting outcomes | deletion AOPC, local/shift stability, proxy leakage, AUROC |
| Inference | paired Wilcoxon tests + seed-level bootstrap 95% CIs |

The hypotheses and metric definitions are preregistered in
[`docs/experiment_design.md`](docs/experiment_design.md). Dataset provenance and
scope are in [`docs/data_card.md`](docs/data_card.md). The post-run correction of
the inferential unit is disclosed in
[`docs/statistical_scope.md`](docs/statistical_scope.md).

## Main results

**The methods were reliable in some model families, but no single proxy captured
all aspects of explanation quality.** Mean intervention faithfulness (Spearman,
higher is better) was:

| Method | Mean | Seed-bootstrap 95% CI |
|---|---:|---:|
| Integrated Gradients | **0.848** | [0.832, 0.859] |
| LIME | 0.775 | [0.763, 0.785] |
| Interventional SHAP | 0.765 | [0.751, 0.782] |

These are descriptive cross-condition means, not universal rankings. For example,
LIME was best for the synthetic MLP (0.810 versus IG 0.792), whereas IG was nearly
exact for logistic models (0.996). Method × model interactions are therefore more
informative than the overall ordering.

| Hypothesis / comparison | Measured result | Conclusion |
|---|---|---|
| H1: inter-method agreement changes from ρ=0 to ρ=0.9 | Δ=+0.003, seed-level p=1.000 | Not supported |
| H1b: attribution leaks to a correlated non-causal proxy | +0.059 proxy share, seed-level p=0.250 | Consistent descriptive effect; not confirmatory |
| H2: faithfulness degrades at maximum shift | Δ=+0.0009, seed-level p=0.750 | Not supported |
| Predictive AUROC under the same shift | Δ=−0.0080, seed-level p=0.250 | Decline in all three seed aggregates; descriptive |
| H3: most stable is automatically most faithful | Winner differed in 28/36 cells (77.8%) | Observed benchmark mismatch |

For H1/H2, paired condition contrasts are first averaged within each seed and the
Wilcoxon test is applied to the three seed aggregates. With only three independent
seeds, the smallest attainable non-zero two-sided exact p-value is 0.25. Cell-level
effects remain useful benchmark descriptions but are not independent replicates.

Stability and faithfulness were positively associated when all 108 condition means
were pooled (Spearman ρ=0.681), yet their within-cell method ranking had mean
correlation −0.028. This is the central caution: a globally stable method can still
be the wrong choice within a particular model and data condition.

![Faithfulness under shift](figures/full/faithfulness_under_shift.png)

![Stability versus intervention faithfulness](figures/full/stability_vs_faithfulness.png)

The full interpretation, negative findings, and condition-specific results are in
[`reports/research_report.md`](reports/research_report.md). Machine-readable tests
are in [`results/full/hypothesis_tests.csv`](results/full/hypothesis_tests.csv).

## Reproduce

Python 3.10–3.12 is supported. The commands below create an isolated environment;
the public real dataset is bundled with scikit-learn and needs no manual download.

```bash
make setup
make test
make smoke       # fast end-to-end verification
make full        # measured benchmark used in the report
```

Direct equivalent:

```bash
uv sync --python 3.12 --extra dev
.venv/bin/python -m xai_shift.cli --config configs/full.yaml
```

All random seeds, sample budgets, and output paths are configuration-driven.
Raw per-condition CSV files are retained beside aggregated metrics and statistical
tests. Figures are exported as 300-DPI PNG and vector PDF.
`make verify` checks the lockfile, tests, committed result-table invariants, and
regenerates the full analysis from raw CSV files.

## Repository map

```text
configs/              smoke and full benchmark definitions
src/xai_shift/        data, models, explainers, metrics, experiment, analysis
tests/                deterministic unit and integration-oriented tests
results/              raw metrics, aggregates, tests, and run metadata
figures/              generated PNG/PDF evidence figures
reports/              scientific report and application-ready summary
docs/                 preregistration and data card
.github/workflows/    tests plus end-to-end smoke CI
```

## Literature connection

The project extends the standardized evaluation agenda of **OpenXAI** by jointly
controlling feature correlation and paired distribution shifts, and by keeping
method agreement, stability, and intervention faithfulness as distinct outcomes.
It also responds to theoretical evidence that common attribution axioms do not
guarantee recovery of model behavior.

- Agarwal et al. (2022), *OpenXAI: Towards a Transparent Evaluation of Model
  Explanations*, NeurIPS Datasets and Benchmarks,
  [doi:10.52202/068431-1148](https://doi.org/10.52202/068431-1148).
- Bilodeau et al. (2024), *Impossibility theorems for feature attribution*,
  PNAS, [doi:10.1073/pnas.2304406120](https://doi.org/10.1073/pnas.2304406120).
- Chen et al. (2024), *Feature Attribution with Necessity and Sufficiency via
  Dual-stage Perturbation Test for Causal Explanation*, ICML,
  [PMLR 235](https://proceedings.mlr.press/v235/chen24d.html).
- Sun, Xia, and Liu (2024), *Data-faithful Feature Attribution*, NeurIPS,
  [doi:10.52202/079017-1428](https://doi.org/10.52202/079017-1428).
- Lundberg and Lee (2017), *A Unified Approach to Interpreting Model Predictions*,
  NeurIPS, [paper](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
- Ribeiro, Singh, and Guestrin (2016), *“Why Should I Trust You?”*, KDD,
  [doi:10.1145/2939672.2939778](https://doi.org/10.1145/2939672.2939778).
- Sundararajan, Taly, and Yan (2017), *Axiomatic Attribution for Deep Networks*,
  ICML, [PMLR 70](https://proceedings.mlr.press/v70/sundararajan17a.html).

## Scientific safeguards

- Validation-only hyperparameter selection; independent tests are not tuned on.
- Identical paired latent cases across synthetic shifts.
- Random attribution as a negative control.
- Measured runtimes and environment metadata retained with outputs.
- Negative AOPC and failed hypotheses are kept rather than filtered.
- “Causal” language is restricted to the known synthetic generator or an explicit
  intervention on the fitted predictor.

## Limitations

Feature replacement at the standardized mean can create implausible combinations,
especially with correlated inputs. Interventional SHAP intentionally breaks feature
dependence; conditional SHAP would answer a different question. Numerical IG is
model-agnostic but can fail on piecewise-constant trees, which is treated as an
observed method/model limitation rather than hidden. The real dataset is small and
the simulated measurement shift is not a clinical deployment study. Three training
seeds provide a reproducible pilot, not a high-powered inferential study. Exact
effect sizes and seed-level contrasts are therefore more informative here than
thresholding p-values. Confirmatory follow-up should add datasets and substantially
more independent training and explainer seeds.

## License and citation

MIT licensed. Citation metadata are in [`CITATION.cff`](CITATION.cff); contribution
and evidence-update rules are in [`CONTRIBUTING.md`](CONTRIBUTING.md).
