# Application-ready research summary

## CV description (2–3 sentences)

Designed and executed a reproducible XAI reliability benchmark testing SHAP, LIME,
and Integrated Gradients under controlled feature correlation, distribution shift,
and direct model interventions. Evaluated three model families on synthetic
ground-truth and public biomedical data across three seeds, separating explanation
agreement, stability, structural recovery, and behavioral faithfulness.

## Achievement-oriented CV bullets

- Built an end-to-end benchmark spanning **108 predictive conditions and 432
  explanation evaluations**, with validation-only model selection, paired shifts,
  bootstrap intervals, statistical tests, CI, and publication-quality figures.
- Found that correlation increased attribution to a known non-causal proxy by
  **5.9 percentage points** in every seed aggregate (seed-level paired Wilcoxon
  **p=0.25**) even though inter-method agreement did not change (p=1.00).
- Demonstrated that the most stable attribution method was not the most
  intervention-faithful in **28/36 conditions (77.8%)**, despite a positive pooled
  stability–faithfulness association.

## Technical outreach summary

I investigated when feature attribution scores reflect measurable model behavior
rather than merely agreeing with one another. The repository combines a known
structural equation with paired correlation/shift stress tests and a public real-data
check; every attribution is compared to direct changes in the same fitted predictor.
The main finding is model-conditional: IG was strongest overall, LIME led on MLPs,
and proxy leakage rose consistently with correlation, while stability rankings
usually failed to select the most faithful method. I would be interested in extending
the design to conditional interventions, representation-level causal tests, and
hierarchical uncertainty across explainer randomness.

## Relevant research groups (verified links)

- **Harvard AI4LIFE / Lakkaraju group** — directly relevant through OpenXAI and
  work on interpretability, safety, and reliability:
  <https://web.stanford.edu/~himalv/>.
- **MIT CSAIL Interactive Robotics Group** — developed controlled benchmarks for
  whether attribution methods recover deliberately planted model features:
  <https://www.csail.mit.edu/news/how-well-do-explanation-methods-machine-learning-models-work>.
- **Oxford Visual Geometry Group and Governance of Emerging Technologies group** —
  perturbation-based attribution and accountable/explainable AI:
  <https://robots.ox.ac.uk/~vgg/publications/2019/Fong19c/> and
  <https://www.oii.ox.ac.uk/research/research-groups/governance-of-emerging-technologies-group-get/>.
- **Stanford Trustworthy AI Research (STAIR)** — measurement science, robustness,
  and reliability under distribution shift: <https://stair.cs.stanford.edu/>.

These are thematic connections only; this project does not claim affiliation or
collaboration with any group.

## Three follow-up research questions

1. Does conditional feature replacement reduce measured proxy leakage without
   masking genuine model reliance, and how sensitive is the conclusion to the
   conditional density estimator?
2. Can one construct shifts with matched AUROC but different decision mechanisms to
   isolate explanation drift from predictive degradation?
3. How do uncertainty intervals change when explainer sampling, model initialization,
   dataset choice, and intervention reference are modeled hierarchically rather than
   collapsed into one seed-level interval?

