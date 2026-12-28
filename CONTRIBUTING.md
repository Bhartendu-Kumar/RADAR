# Contributing

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,parquet]'
```

Before submitting a change:

```bash
ruff check .
mypy src/radar
pytest
python -m build
python -m twine check dist/*
python scripts/check_release.py
```

## Change standards

- Keep provider integrations inside `radar.inference` and outside statistical
  modules. Inputs to the method remain explicit scores, labels, probe
  predictions, numeric features, and prompt identities.
- New backends must use runtime/environment credentials, perform no import-time
  I/O, expose explicit network/download behavior, and emit the shared
  `InferenceOutput` contract.
- Preserve prompt-level sampling. Do not silently change equal-prompt weighting
  to equal-answer weighting.
- Keep repair, adoption, and audit prompts disjoint in end-to-end runs.
- State whether a statistic is descriptive, asymptotic, or finite-sample.
- Never turn non-rejection, proxy agreement, or lower calibration error into a
  safety or semantic-correctness claim.
- Add focused tests for every statistical or serialization behavior change.
- Maintain backward compatibility within a minor release or document a
  migration.
- Do not commit credentials, private datasets, generated runs, model weights,
  internal paths, cloud configuration, or machine-specific metadata.

## Pull requests

Use a focused branch. Explain the behavior change, sampling assumptions,
validation commands, and any limitation that remains. Changes to formulas
should identify the corresponding paper result or provide an independently
reviewable derivation.

By contributing, you agree that your contribution is licensed under MIT.
