# Security and Privacy

## Threat model

The release assumes data and configuration may contain mistakes and may be
sensitive. It does not claim to sandbox malicious binary parser exploits.

Controls include:

- no telemetry or implicit cloud control-plane/subscription discovery;
- no network access outside the explicit `radar collect` workflow;
- environment/runtime-only credentials that are never serialized;
- HTTPS required for every non-local configurable endpoint unless a
  credential-free private-cluster override is explicit;
- remote model code disabled and safetensors required for Transformers loads;
- strict keys and a size limit for YAML;
- YAML aliases disabled;
- JSON-only models; no pickle or dynamic imports from configuration;
- finite, bounded probability validation;
- immutable defensive copies of validated in-memory arrays;
- bounded audit allocations and exact input-byte provenance;
- private collection checkpoints bound to exact configuration and prompt bytes;
- immutable output directories and atomic publication;
- run-bundle SHA-256 integrity manifests and bounded verification;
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

The `apply` and `collect` commands write row-level data and therefore produce
sensitive outputs. Collection checkpoints contain the same row-level material
completed so far. Collection CSVs contain model responses only when
`include_response_text: true` is explicit; response retention defaults to
disabled. CSVs, manifests, and checkpoints are mode `0600` on POSIX and are
never part of the end-to-end aggregate run bundle. Do not open untrusted model
responses in spreadsheet software without applying the spreadsheet's
recommended CSV-injection controls.

## Inference boundary

Importing RADAR never starts a network request or model download.
`radar collect` performs only the backend operation declared in its strict
configuration. API credentials and custom gateway headers are resolved from
named environment variables at request time and are not stored on backend
configuration. Vertex uses a named access-token environment or Google
Application Default Credentials. Bedrock and SageMaker use the standard boto3
credential chain. These SDKs are instantiated only for an explicitly selected
backend. Local HTTP is allowed for development servers; non-local endpoints
require HTTPS by default. Physically isolated clusters can explicitly set
`allow_insecure_http: true`, but only when API-key, organization, and custom
header environments are all absent. This prevents secret transport but does
not encrypt prompts or responses; internal TLS remains preferred.
Standard HTTP client environments such as `SSL_CERT_FILE`, `HTTPS_PROXY`, and
`NO_PROXY` can configure enterprise trust and routing without putting their
values in YAML or artifacts.

`radar doctor` is offline. It reports whether named credential environment
variables are set but never reads their values into its report, initializes a
cloud SDK client, contacts metadata services, or probes an endpoint. AWS and
Google default credential chains are reported as deferred checks because
resolving them can involve platform-specific services.

Transformers defaults to `local_files_only: true`, `trust_remote_code: false`,
and safetensors-only model loading. Setting `local_files_only: false` is an
explicit request to let Hugging Face resolve model files; gated repositories
should use the standard `HF_TOKEN` environment variable. Hidden states and
responses may encode sensitive input information even when projected.

## Reproducibility without leakage

Each table is parsed from a private temporary snapshot. The manifest records
the SHA-256 and byte size of those exact bytes for each role, plus the
configuration hash and package version. It intentionally omits filenames and
resolved paths. Keep a separate access-controlled data inventory if hashes
need to be mapped back to source assets.

`radar verify` treats a run directory as untrusted input. It rejects symlinks,
unknown files, non-private POSIX modes, oversized or non-finite JSON, duplicate
keys, unsupported schemas, invalid serialized models, and any digest or size
mismatch before reports are compared.

## Dependencies

Pin exact versions in deployment environments and review upstream advisories.
The project constrains compatible ranges but does not vendor numerical,
serialization, HTTP, cloud-authentication, model-runtime, or tabular
dependencies.
