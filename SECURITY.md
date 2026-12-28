# Security Policy

## Supported versions

Security fixes are applied to the latest released minor version.

## Reporting a vulnerability

Do not open a public issue with exploit details, credentials, private data, or
provider configuration. Use the repository's private vulnerability-reporting
channel after the public GitHub repository is created. Until then, contact a
maintainer through an existing private project channel.

Include the affected version, a minimal reproduction using synthetic data, the
expected impact, and any proposed mitigation. Do not include production rows,
tokens, cloud identifiers, model endpoints, or internal paths.

## Scope

High-priority issues include:

- arbitrary code execution through configuration or model loading;
- path traversal or overwrite outside an explicitly selected run directory;
- credentials, raw rows, prompt IDs, or host metadata written to artifacts;
- network or telemetry behavior that is not explicitly documented;
- invalid statistical output presented as a successful certified result;
- dependency confusion or compromised release artifacts.

Scientific disagreements that do not create a security or integrity failure
belong in ordinary issues or discussions.

## User responsibilities

RADAR processes local data in the current Python process. Use filesystem
permissions, encryption, retention controls, and an isolated environment
appropriate to your data. CSV and Parquet parsers are dependencies, not a
malware sandbox; do not process hostile files on a privileged host.

Never put credentials in configuration files. The statistical workflow does
not need API keys, cloud subscriptions, model endpoints, or GPU
configuration. The opt-in collection workflow resolves named environment
variables or standard cloud credential chains at runtime and must run with a
least-privilege account.
