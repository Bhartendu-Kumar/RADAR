# Changelog

All notable changes follow [Keep a Changelog](https://keepachangelog.com/) and
semantic versioning.

## [Unreleased]

### Added

- Opt-in asynchronous inference and collection protocols for custom backends,
  score extractors, and feature extractors.
- OpenAI-compatible chat-completions collection with environment-only
  credentials, bounded retries, and token log-probability features.
- Local Hugging Face Transformers collection with safe model loading,
  full-token statistics, and projected hidden-state features.
- Strict `radar collect` YAML/JSONL workflow and private atomic CSV output.

### Changed

- Centralized strict YAML parsing so pipeline and collection configurations
  share alias rejection, size limits, scalar validation, and path resolution.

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
