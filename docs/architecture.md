# Architecture

RADAR separates statistical roles from infrastructure. The core library has no
provider client, model downloader, job launcher, telemetry, or cloud SDK.

## Layers

1. **Data contract** (`data.py`, `io.py`) validates bounded scores, labels,
   prompt identities, optional probe predictions, and numeric features.
2. **Models** (`calibrators/`, `probes.py`) expose small fit/predict/serialize
   interfaces. Serialization is JSON and contains numeric parameters only.
3. **Inference** (`metrics.py`, `adoption.py`, `audit.py`, `drift.py`) consists
   of pure numerical operations over validated arrays.
4. **Orchestration** (`config.py`, `pipeline.py`) binds disjoint roles, writes
   a manifest, and publishes artifacts atomically.
5. **Interfaces** (`cli.py`, package exports) provide the same operations to
   shell and Python users.

## Extension points

- Add a calibrator by implementing `BaseCalibrator`, safe JSON serialization,
  and a certified whole-domain `max_deviation` bound.
- Train any external correctness probe and provide its bounded predictions in
  the configured probe column.
- Precompute any fixed numeric audit features. The audit conditions on the
  declared feature map; data-dependent feature selection using audit outcomes
  invalidates the reported test.
- Convert provider-specific outputs to the tabular contract outside this
  repository.

Executable plugins are intentionally unsupported. They complicate provenance,
expand the attack surface, and make a public run configuration insufficient to
describe behavior.

## Artifact boundary

A run directory is immutable: RADAR refuses to overwrite it. It contains model
parameters, aggregate reports, a configuration hash, and input hashes. It does
not contain raw records, prompt IDs, absolute input paths, environment dumps, or
hardware inventory.
