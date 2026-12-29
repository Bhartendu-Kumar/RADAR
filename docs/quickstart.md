# Quickstart

## Installed-wheel demo

Create a clean environment and install the immutable release artifact:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install \
  "radar-calibration @ https://github.com/Bhartendu-Kumar/RADAR/releases/download/v0.4.0/radar_calibration-0.4.0-py3-none-any.whl"
```

Run the complete method without credentials or network access:

```bash
radar demo radar-demo
```

The command creates deterministic synthetic role data and executes repair,
held-out adoption, residual diagnosis, and descriptive drift. It refuses to
overwrite an existing directory. Inspect:

```text
radar-demo/
├── radar.yaml
├── data/
└── run/
    ├── manifest.json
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
```

The doctor performs no network access. It checks strict configuration, input
contracts, prompt-role separation, optional dependencies, credential source
names, unresolved example placeholders, and immutable output destinations.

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
