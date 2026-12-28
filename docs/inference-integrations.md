# Inference Integrations

The inference layer converts model outputs into the existing RADAR table. It
does not change repair, adoption, or diagnosis and is never required when
scores and features already exist.

## Supported foundation backends

### OpenAI-compatible HTTP

The adapter calls `POST /chat/completions` with one choice and optional token
log probabilities. This covers OpenAI-compatible hosted APIs and servers such
as vLLM, TGI, Ollama, and LM Studio only to the extent that each server
implements those fields. Capability support should be checked against the
server and model version.

Non-local endpoints must use HTTPS. `api_key_env` and `organization_env` name
environment variables; literal credentials are not valid configuration.
Transient transport failures, HTTP 429, and HTTP 5xx responses use bounded
exponential retries. Responses are streamed with a 16 MiB limit; retryable
error bodies are closed without being read. Provider response bodies are not
copied into errors.

The returned top-token probabilities do not necessarily cover the whole
vocabulary. Their reported entropy is therefore an entropy lower bound. The
selected-token log probability retains its usual meaning. The top-two
probability margin is included when the provider returns at least two
candidates.

### Hugging Face Transformers

The local adapter supports causal language models accepted by
`AutoModelForCausalLM`. It requests generated-token logits and computes exact
full-vocabulary entropy and probability margins. If enabled, it runs a second
forward pass over the completed sequence and pools generated-token hidden
states.

Safe defaults are:

- local files only;
- no remote model code;
- safetensors-only weights;
- serialized generation per backend instance;
- CPU unless CUDA or MPS is available, or a device is explicitly selected.

Hidden vectors are L2-normalized by default and passed through a deterministic
Gaussian projection before CSV output. The projection seed and dimension are
part of configuration. Projection reduces storage; it does not anonymize the
representation.

## Confidence signals

- `token_probability` is the geometric mean generated-token probability,
  `exp(mean(token_logprob))`. It avoids numerical underflow and reduces—but
  does not remove—length dependence.
- `verbalized_confidence` requires the entire model response to be strict JSON
  with a configured numeric field in `[0, 1]`. Prompting and JSON schema
  enforcement remain the caller's responsibility.
- `token_statistics` emits mean/minimum selected-token log probability,
  entropy, margin, and numeric availability indicators. Unavailable optional
  statistics use zero together with an availability value of zero, preserving
  a fixed CSV schema without treating the placeholder as observed.
- `hidden_projection` emits a fixed number of deterministic numeric features
  from a pooled local-model hidden state.

These are model signals, not calibrated correctness probabilities. They become
confidence estimates only through an appropriate RADAR repair and adoption
workflow.

## Custom adapters

Applications can implement `InferenceBackend`, `ScoreExtractor`, and
`FeatureExtractor` from `radar.inference`. The asynchronous backend contract
returns `InferenceOutput`; the shared runner handles bounded concurrency,
stable answer IDs, output ordering, lifecycle cleanup, and validation.

Custom classes are passed as Python objects:

```python
from radar.inference import (
    CollectionSettings,
    GenerationConfig,
    TokenProbabilityScore,
    run_collection,
)

observations = await run_collection(
    requests,
    backend=my_backend,
    generation=GenerationConfig(max_new_tokens=128),
    score_extractor=TokenProbabilityScore(),
    settings=CollectionSettings(max_concurrency=8),
)
```

YAML intentionally cannot import a class or execute plugin code.

## Planned adapters

Anthropic, Google Gemini, and native vLLM Python adapters can implement the
same protocol without changing the statistical core. They are not represented
by placeholder code in this foundation. Direct adapters should be added only
with capability-specific tests because log-probability and hidden-state
availability differs across providers.
