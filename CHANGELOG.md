# Changelog

All notable changes follow [Keep a Changelog](https://keepachangelog.com/) and
semantic versioning.

## [Unreleased]

## [0.4.0] - 2026-12-29

### Added

- Packaged `radar demo` workflow for a deterministic, credential-free
  end-to-end first run from an installed wheel.
- Offline `radar doctor` checks for configuration, input contracts, optional
  dependencies, credential sources, template placeholders, and output safety.
- Filtered human-readable provider discovery with local dependency readiness.
- Synchronous and asynchronous collection facades and `python -m radar`
  support.
- Stable machine-readable error codes and optional JSON CLI errors.
- Public package metadata links for source, documentation, issues, and
  changelog.

### Changed

- Public documentation now leads with immutable GitHub release installation
  rather than editable source installation.
- Atomic private text writing is shared by generated demo configuration and
  data artifacts.

## [0.3.0] - 2026-12-29

### Added

- Native AWS SageMaker, Azure ML online endpoint, and Vertex custom endpoint
  adapters for OpenAI-shaped vLLM/LMI containers.
- Maintained RunPod, Modal, Baseten, Hugging Face Inference Endpoint,
  CoreWeave, BentoML, and Lambda-hosted vLLM deployment presets.
- Environment-backed custom gateway headers with reserved-header validation.
- Bring-your-own-credential cloud examples covering API keys, proxy tokens,
  AWS credential chains, Google ADC, endpoint URLs, and deployment selectors.

### Changed

- Extracted reusable cancellation-safe SDK execution and Google credential
  resolution shared by native cloud backends.
- Provider discovery and documentation now distinguish portable
  chat-completions deployments from signed/native cloud endpoint contracts.

## [0.2.0] - 2026-12-28

### Added

- Opt-in asynchronous inference and collection protocols for custom backends,
  score extractors, and feature extractors.
- OpenAI-compatible chat-completions collection with environment-only
  credentials, bounded retries, and token log-probability features.
- Native Azure OpenAI, Anthropic, Gemini Developer API, Vertex AI, and Amazon
  Bedrock Converse adapters.
- Maintained presets for popular OpenAI-compatible hosted APIs and local GPU
  servers, with `radar providers` capability discovery.
- Local Hugging Face Transformers collection with safe model loading,
  full-token statistics, and projected hidden-state features.
- Strict `radar collect` YAML/JSONL workflow and private atomic CSV output.
- Validation-tested provider examples, capability-specific strict
  configuration, and verbalized-confidence fallback for APIs without portable
  token log probabilities.

### Changed

- Centralized strict YAML parsing so pipeline and collection configurations
  share alias rejection, size limits, scalar validation, and path resolution.
- Centralized bounded HTTP transport, provider request profiles, credential
  resolution, and safe response handling across remote adapters.

## [0.1.0] - 2026-12-28

### Added

- Provider-neutral CSV and optional Parquet data contract.
- Prompt-weighted isotonic, PAIC, Platt, and temperature recalibration.
- Optional bounded logistic correctness probe.
- Finite-sample paired-betting adoption gate.
- Prompt-clustered linear and random-feature RBF residual audits.
- Descriptive score and probe drift reports.
- Strict YAML pipeline, atomic private artifacts, and safe JSON models.
- Standalone fit/apply commands and a complete synthetic shift example.
