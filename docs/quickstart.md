# Quickstart

## Installed-wheel demo

Create a clean environment and install the immutable release artifact:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install \
  "radar-calibration @ https://github.com/Bhartendu-Kumar/RADAR/releases/download/v0.6.0/radar_calibration-0.6.0-py3-none-any.whl"
```

Run the complete method without credentials or network access:

```bash
radar demo radar-demo
```

The command creates deterministic synthetic role data and executes repair,
held-out adoption, review-policy certification, residual diagnosis, and
descriptive drift. It refuses to overwrite an existing directory. Inspect:

```text
radar-demo/
├── radar.yaml
├── data/
└── run/
    ├── manifest.json
    ├── integrity.json
    ├── summary.json
    ├── models/
    └── reports/
```

Use `radar demo radar-smoke --quick` for a smaller CI smoke test.

## Validate a real project

RADAR has two explicit entry paths:

```bash
# Existing scores/features: run statistical RADAR directly.
radar doctor radar.yaml
radar run radar.yaml

# Model endpoint or local model: collect the provider-neutral table first.
radar doctor collect.yaml
radar collect collect.yaml
# After an interruption, only exact-matching work can resume.
radar collect collect.yaml --resume
```

The doctor performs no network access. It checks strict configuration, input
contracts, prompt-role separation, optional dependencies, credential source
names, unresolved example placeholders, and immutable output destinations.

Verify or compare aggregate runs before consuming them:

```bash
radar verify run/
radar compare previous-run/ run/
```

Comparison is descriptive. Adoption and optional policy certificates remain
the only finite-sample deployment evidence.

## Optional policy and richer diagnostics

Add a fresh labeled policy role and predeclare the complete threshold family:

```yaml
data:
  policy: data/policy.csv

policy:
  thresholds: [0.50, 0.60, 0.70, 0.80, 0.90]
  review_cost: 0.10
  loss_limit: 0.20
  alpha: 0.05

metrics:
  bins: 10
  bin_strategy: quantile  # uniform, quantile, or cube_root
  bootstrap_draws: 999   # zero disables descriptive intervals
  bootstrap_seed: 2027
  confidence_level: 0.95
```

The policy prompts must be disjoint from probe training, repair, adoption, and
audit prompts. If no threshold receives simultaneous evidence below the loss
limit, RADAR emits no certified policy.

## Python

```python
from radar import RadarPipeline, collect

collection = collect("collect.yaml")
result = RadarPipeline.from_yaml("radar.yaml").run()
```

Async applications use `await radar.collect_async("collect.yaml")`. Provider
credentials remain in environment variables or standard cloud credential
chains; they are never accepted as configuration values or persisted in
artifacts.
