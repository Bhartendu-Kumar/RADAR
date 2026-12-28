# Inference Integrations

The optional inference layer converts model outputs into the provider-neutral
RADAR table. It does not change repair, adoption, or diagnosis, and it is not
required when scores and features already exist.

## Install and discover

```bash
# All hosted/native HTTP providers, Google ADC, and Bedrock
python -m pip install 'radar-calibration[providers]'

# Or install only one integration family
python -m pip install 'radar-calibration[openai-compatible]'
python -m pip install 'radar-calibration[google]'
python -m pip install 'radar-calibration[bedrock]'
python -m pip install 'radar-calibration[transformers]'

# Machine-readable catalogue of built-in types and capabilities
radar providers
```

Provider presets supply the public base URL and conventional credential
environment name. They never contain a credential. Use
`type: openai_compatible` with an explicit `base_url` for RunPod, Modal,
Baseten, a private gateway, or any other deployment implementing the
chat-completions protocol.

## Capability matrix

`Yes` means the protocol has a usable token-logprob contract. `Model` means
support depends on the selected model, deployment, or upstream route. A
provider can change its contract; `radar providers` reports the package's
maintained view, while the provider's documentation remains authoritative.

| Backend `type` | Protocol | Credential source | Token logprobs | Hidden states |
|---|---|---|---:|---:|
| `azure_openai` | Native Azure chat completions | `AZURE_OPENAI_API_KEY` or bearer-token env | Model | No |
| `anthropic` | Anthropic Messages | `ANTHROPIC_API_KEY` | No | No |
| `gemini` | Gemini Developer API | `GEMINI_API_KEY` | Model | No |
| `vertex_ai` | Vertex AI `generateContent` | access-token env or Google ADC | Model | No |
| `bedrock` | Amazon Bedrock Converse | boto3/AWS credential chain | No | No |
| `transformers` | Local Hugging Face model | local files by default | Yes | Yes |
| `openai` | OpenAI-compatible preset | `OPENAI_API_KEY` | Model | No |
| `openrouter` | OpenAI-compatible preset | `OPENROUTER_API_KEY` | Model | No |
| `together` | OpenAI-compatible preset | `TOGETHER_API_KEY` | Yes | No |
| `fireworks` | OpenAI-compatible preset | `FIREWORKS_API_KEY` | Yes | No |
| `groq` | OpenAI-compatible preset | `GROQ_API_KEY` | No | No |
| `deepseek` | OpenAI-compatible preset | `DEEPSEEK_API_KEY` | Yes | No |
| `mistral` | OpenAI-compatible preset | `MISTRAL_API_KEY` | Model | No |
| `xai` | OpenAI-compatible preset | `XAI_API_KEY` | Model | No |
| `cerebras` | OpenAI-compatible preset | `CEREBRAS_API_KEY` | Yes | No |
| `sambanova` | OpenAI-compatible preset | `SAMBANOVA_API_KEY` | Yes | No |
| `nvidia_nim` | OpenAI-compatible preset | `NVIDIA_API_KEY` | Model | No |
| `huggingface` | Inference Providers router | `HF_TOKEN` | Model | No |
| `perplexity` | OpenAI-compatible preset | `PERPLEXITY_API_KEY` | No | No |
| `cohere` | Cohere compatibility API | `COHERE_API_KEY` | No | No |
| `vllm` | Local OpenAI-compatible server | none by default | Yes | No |
| `sglang` | Local OpenAI-compatible server | none by default | Yes | No |
| `tgi` | Local OpenAI-compatible server | none by default | Yes | No |
| `ollama` | Local OpenAI-compatible server | none by default | Yes | No |
| `lm_studio` | Local OpenAI-compatible server | none by default | Model | No |

Presets are protocol integrations, not promises that every model accepts every
generation field. RADAR omits redundant `n=1` and default `top_p=1` fields,
uses Together's legacy token-logprob shape, and rejects known-impossible
logprob or seed combinations during configuration loading. For OpenAI or Azure
reasoning deployments that reject `max_tokens`, set:

```yaml
backend:
  max_tokens_field: max_completion_tokens
  send_temperature: false
```

## Native setup

Complete, validation-tested configurations are under
[`examples/inference/`](../examples/inference/):

| Provider | Example | Minimal runtime setup |
|---|---|---|
| Azure OpenAI | `azure-openai.yaml` | set endpoint, deployment, and `AZURE_OPENAI_API_KEY` |
| Anthropic | `anthropic.yaml` | set model and `ANTHROPIC_API_KEY` |
| Gemini | `gemini.yaml` | set model and `GEMINI_API_KEY` |
| Vertex AI | `vertex-ai.yaml` | set project/model and configure ADC, or set `GOOGLE_OAUTH_ACCESS_TOKEN` |
| Bedrock | `bedrock.yaml` | set model/region and configure the normal AWS credential chain |
| OpenRouter | `openrouter.yaml` | set model and `OPENROUTER_API_KEY` |
| vLLM | `vllm.yaml` | serve the model at `http://localhost:8000/v1` |

Azure API-key authentication is the default. To use an Entra bearer token
instead:

```yaml
backend:
  type: azure_openai
  deployment: my-deployment
  endpoint: https://my-resource.openai.azure.com
  api_key_env: null
  bearer_token_env: AZURE_OPENAI_BEARER_TOKEN
```

Vertex regional endpoints are derived from `location`; `global` uses the
global endpoint. Set `vertex_endpoint` only when Google documents a different
endpoint for the selected location or environment.

Bedrock uses `boto3.Session`, so profiles, environment variables, workload
roles, and instance/container roles work through the standard AWS chain. RADAR
does not parse or serialize AWS credentials.

## Confidence signals

Use token signals only when the exact provider/model returns generated-token
logprobs:

```yaml
signals:
  score: token_probability
  token_statistics: true
```

`token_probability` is
`exp(mean(generated_token_logprob))`. Hosted APIs often return only top-k
alternatives, so reported entropy is a lower bound. The selected-token
probability remains valid. Probability margin is present when at least two
alternatives are returned.

For Anthropic, Bedrock, Groq, Cohere, Perplexity, or any model without portable
logprobs, require strict JSON confidence in the prompt and configure:

```yaml
backend:
  request_logprobs: false  # omit for native backends without this option
signals:
  score: verbalized_confidence
  verbalized_field: confidence
  token_statistics: false
```

The entire response must be one JSON object whose selected field is numeric
and in `[0, 1]`; markdown fences and surrounding prose are rejected. See
`prompts-confidence.jsonl` for a prompt contract. Verbalized confidence is a
raw model signal, not a calibrated probability; RADAR's repair/adopt/diagnose
workflow still applies.

Only local `transformers` can expose hidden states. It loads safetensors with
remote model code disabled, uses local files by default, computes exact
full-vocabulary token statistics, and can emit deterministic projected hidden
features. Projection reduces storage but does not anonymize representations.

## Collection safety

```bash
radar collect examples/inference/anthropic.yaml
```

Configuration is strict and non-executable. Secrets are resolved from named
environment variables only at request time and are never written to summaries
or CSV files. Non-local HTTP endpoints require HTTPS; URL user information,
queries, and fragments are rejected. Responses are streamed with a 16 MiB
limit, provider response bodies are not copied into errors, and transient
retries are bounded. Output is atomic, private (`0600` on POSIX), ordered, and
never overwritten.

Retries after transport failures can repeat a provider request when the remote
side accepted it before the connection failed. Set `max_retries: 0` when
duplicate billing is less acceptable than collection interruption.

## Custom adapters

Applications can implement `InferenceBackend`, `ScoreExtractor`, and
`FeatureExtractor` from `radar.inference`. The asynchronous backend returns
`InferenceOutput`; the shared runner handles bounded concurrency, stable
answer IDs, output ordering, lifecycle cleanup, and validation.

```python
observations = await run_collection(
    requests,
    backend=my_backend,
    generation=GenerationConfig(max_new_tokens=128),
    score_extractor=TokenProbabilityScore(),
    settings=CollectionSettings(max_concurrency=8),
)
```

Custom classes are passed as Python objects. YAML intentionally cannot import
a class or execute plugin code.
