# Architecture

RADAR separates statistical roles from infrastructure. The numerical core has
no provider client, model downloader, job launcher, telemetry, or cloud SDK.
Optional inference adapters live behind a narrow, provider-neutral collection
contract.

## Layers

1. **Data contract** (`data.py`, `io.py`) validates bounded scores, labels,
   prompt identities, optional probe predictions, and numeric features.
2. **Models** (`calibrators/`, `probes.py`) expose small fit/predict/serialize
   interfaces. Serialization is JSON and contains numeric parameters only.
3. **Statistical procedures** (`metrics.py`, `adoption.py`, `audit.py`,
   `policy.py`, `drift.py`) are pure numerical operations over validated
   arrays.
4. **Optional collection** (`inference/`) binds explicit backends to scalar
   score and fixed-feature extractors, then writes the standard tabular
   contract.
5. **Orchestration** (`config.py`, `pipeline.py`) binds disjoint roles, writes
   a manifest, and publishes artifacts atomically.
6. **Interfaces** (`cli.py`, package exports) provide the same operations to
   shell and Python users.
7. **Product diagnostics** (`doctor.py`, `demo.py`) provide an offline
   readiness check and an installed-wheel first run without adding telemetry
   or implicit network behavior.
8. **Run lifecycle** (`artifacts.py`, `runs.py`) seals aggregate bundles with
   content digests, verifies bounded JSON and serialized models, and compares
   only verified runs.

## Extension points

- Add a calibrator by implementing `BaseCalibrator`, safe JSON serialization,
  and a certified whole-domain `max_deviation` bound.
- Train any external correctness probe and provide its bounded predictions in
  the configured probe column.
- Precompute any fixed numeric audit features. The audit conditions on the
  declared feature map; data-dependent feature selection using audit outcomes
  invalidates the reported test.
- Implement `InferenceBackend`, `ScoreExtractor`, or `FeatureExtractor` in
  application code and pass the object to the collection runner. Custom code
  is never imported from YAML.

Executable configuration plugins remain intentionally unsupported. They
complicate provenance, expand the attack surface, and make a public run
configuration insufficient to describe behavior.

Provider discovery reports capabilities and installed extras but never imports,
installs, or enables third-party plugins. `radar doctor` validates local
configuration, data, dependencies, and named credential availability without
contacting an endpoint.

Discovery classifies integrations as hosted APIs, managed endpoints,
self-hosted servers, or local models. The same OpenAI-compatible adapter
serves VM, container, Slurm, Ray Serve, and Kubernetes runtimes; presets carry
only safe defaults and capability metadata, never deployment orchestration.

Collection recovery uses a private append-only JSONL checkpoint. Its header
binds the package version, configuration hash, exact prompt-file hash, sample
count, and response-retention policy. Resumption reuses only validated
completed job indices. The final CSV and sanitized provenance manifest remain
no-overwrite artifacts.

## Artifact boundary

A run directory is immutable: RADAR refuses to overwrite it. It contains model
parameters, aggregate reports, a configuration hash, and input hashes. It does
not contain raw records, prompt IDs, absolute input paths, environment dumps, or
hardware inventory. `integrity.json` hashes every other artifact and is written
only after the bundle is complete.
