# Contributing

Contributions that improve the benchmark's validity, reproducibility, or scope are
welcome. Please open an issue before a large methodological change so that the
estimand and comparison protocol remain explicit.

## Local checks

```bash
make setup
make verify
make smoke
```

`make verify` checks the lockfile, unit tests, committed evidence artifacts, and
regenerates the full analysis from the raw result tables. A change to a metric or
statistical test should include a focused test and an explanation of whether it
changes an existing reported result.

## Research changes

- Keep test data out of model and hyperparameter selection.
- Preserve failed hypotheses and negative outcomes.
- Distinguish interventions on a fitted model from real-world causal claims.
- Document post-run analysis corrections rather than silently rewriting the
  original experimental design.
- Commit configuration, raw metrics, aggregation code, and updated figures
  together when evidence changes.

Small fixes can be submitted directly. For new datasets, models, or attribution
methods, describe licensing, preprocessing, compute cost, and the intended
comparison unit in the pull request.
