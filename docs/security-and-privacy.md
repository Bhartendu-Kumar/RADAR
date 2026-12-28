# Security and Privacy

## Threat model

The release assumes data and configuration may contain mistakes and may be
sensitive. It does not claim to sandbox malicious binary parser exploits.

Controls include:

- no network, telemetry, provider, cloud, or GPU APIs;
- strict keys and a size limit for YAML;
- YAML aliases disabled;
- JSON-only models; no pickle or dynamic imports from configuration;
- finite, bounded probability validation;
- immutable defensive copies of validated in-memory arrays;
- bounded audit allocations and exact input-byte provenance;
- immutable output directories and atomic publication;
- relative artifact names without traversal;
- owner-only output modes on POSIX;
- no raw data, prompt IDs, file paths, environment values, or hardware details
  in manifests;
- a release scan for common secret files and machine-specific paths.

## Handling sensitive datasets

Use an encrypted filesystem and an isolated unprivileged environment. Restrict
the parent directory before running because input files remain under user
control. Review aggregate reports for small-group disclosure before sharing
them; RADAR does not implement differential privacy.

The `apply` command writes one output row per input row and therefore produces
sensitive row-level data. Its output is mode `0600` on POSIX and is never part
of the end-to-end aggregate run bundle.

## Reproducibility without leakage

Each table is parsed from a private temporary snapshot. The manifest records
the SHA-256 and byte size of those exact bytes for each role, plus the
configuration hash and package version. It intentionally omits filenames and
resolved paths. Keep a separate access-controlled data inventory if hashes
need to be mapped back to source assets.

## Dependencies

Pin exact versions in deployment environments and review upstream advisories.
The project constrains compatible ranges but does not vendor NumPy, SciPy,
PyYAML, pandas, or PyArrow.
