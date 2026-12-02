# Preregistered experimental design

## Scope

The benchmark asks whether a feature ranking agrees with *measured changes in the
same trained model*. It does not infer that a feature causes an outcome in the
world. Synthetic labels have a known structural equation; real-data labels do
not.

## Hypotheses

1. **H1 — correlated features:** agreement among SHAP, LIME, and numerical
   Integrated Gradients changes as the signal–proxy correlation rises from 0 to
   0.9, and attribution mass leaks to the non-structural proxy.
2. **H2 — distribution shift:** attribution–intervention rank agreement changes
   between the in-distribution test and the strongest shift. Predictive AUROC is
   reported alongside it, preventing explanation drift from being hidden by a
   single performance number.
3. **H3 — stability versus faithfulness:** local ranking stability is not a
   sufficient proxy for intervention faithfulness. Their association is tested
   across conditions rather than assumed.

## Independent variables

- Training signal–proxy correlation: 0.0, 0.5, 0.9.
- Shift strength: 0.0, 0.5, 1.0. At strength 1, the synthetic proxy correlation
  reverses and a causal feature's mean shifts; the label equation is unchanged.
- Models: logistic regression, random forest, and a two-layer MLP.
- Attributions: Monte Carlo interventional SHAP, continuous LIME, numerical
  Integrated Gradients, and random rankings as a negative control.

## Outcomes

- **Intervention faithfulness:** per-instance Spearman correlation between
  absolute attribution and `|f(x) - f(x with feature j set to its training
  mean)|`, averaged over instances. Higher is better.
- **Deletion AOPC:** average predicted-class confidence drop while replacing the
  three highest-ranked features. Higher is better, but negative values are
  possible and retained.
- **Local stability:** rank agreement after fixed Gaussian input noise of 0.05
  training standard deviations. Higher is more stable, not necessarily faithful.
- **Shift stability:** attribution rank agreement for paired test instances versus
  the in-distribution condition.
- **Proxy leakage:** attribution share assigned to the synthetic non-causal proxy
  within the signal/proxy pair. Lower is better only with respect to the known
  structural equation; the model may genuinely have learned the proxy.

## Controls against leakage

Hyperparameters are selected on validation AUROC. The test labels never enter
selection, attribution, or perturbation generation. Test shifts are fixed before
model training. Identical sample indices and latent synthetic test cases support
paired comparisons. The full configuration uses three independent seeds.

## Statistical analysis

Paired two-sided Wilcoxon signed-rank tests compare the lowest/highest correlation
and ID/maximum-shift conditions. Nonparametric 95% bootstrap confidence intervals
summarize seed-level means. H3 uses Spearman association across aggregated
method/model/condition cells. Exact effect sizes and unadjusted exploratory
p-values are reported; with only three seeds, inference is explicitly modest.

### Post-run inference-unit clarification (2 December 2026)

The original design specified paired endpoint tests but did not explicitly state
whether model/method cells or training seeds were the independent units. The public
v0.2 analysis averages paired cell contrasts within each seed and applies Wilcoxon
tests to the three seed aggregates. This prevents pseudo-replication. It is an
analysis correction made after the full run, not part of the original preregistration;
the unchanged v0.1 baseline remains visible in Git history. See
`docs/statistical_scope.md`.

