# Inference Integrations

The optional inference layer converts model outputs into the provider-neutral
RADAR table. It does not change repair, adoption, or diagnosis, and it is not
required when scores and features already exist.

## Install and discover

```bash
WHEEL="https://github.com/Bhartendu-Kumar/RADAR/releases/download/v0.5.0/radar_calibration-0.5.0-py3-none-any.whl"

# All hosted/native HTTP providers, Google ADC, and Bedrock
python -m pip install "radar-calibration[providers] @ ${WHEEL}"

# Or install only one integration family
python -m pip install "radar-calibration[openai-compatible] @ ${WHEEL}"
python -m pip install "radar-calibration[google] @ ${WHEEL}"
python -m pip install "radar-calibration[bedrock] @ ${WHEEL}"
python -m pip install "radar-calibration[sagemaker] @ ${WHEEL}"
python -m pip install "radar-calibration[azure-ml] @ ${WHEEL}"
python -m pip install "radar-calibration[transformers] @ ${WHEEL}"

# Human-readable readiness or stable machine-readable discovery
radar providers --format table
radar providers --status
```

Provider presets supply the public base URL and conventional credential
environment name. They never contain a credential. Use
deployment-specific presets with an explicit `base_url` for managed or
self-hosted GPU endpoints. Use `type: openai_compatible` for any other
deployment implementing the same chat-completions contract.

Before spending provider quota, run `radar doctor collect.yaml`. It validates
the configuration and prompt file, reports missing extras and named credential
sources, and checks output safety without making a network request. Use
`--format json` for automation.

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
| `sagemaker` | SageMaker real-time endpoint with OpenAI-shaped container | boto3/AWS credential chain | Model | No |
| `azure_ml` | Azure ML scoring URI with OpenAI-shaped container | key/token env | Model | No |
| `vertex_endpoint` | Vertex custom endpoint `rawPredict`/`invoke` | access-token env or Google ADC | Model | No |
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
| `huggingface_endpoint` | Dedicated Inference Endpoint | `HF_TOKEN` | Model | No |
| `runpod` | RunPod Serverless vLLM | `RUNPOD_API_KEY` | Yes | No |
| `modal` | Modal vLLM deployment | proxy token or environment-backed headers | Model | No |
| `baseten` | Baseten shared Model API | `BASETEN_API_KEY` | Model | No |
| `baseten_deployment` | Baseten dedicated model | `BASETEN_API_KEY` | Model | No |
| `coreweave` | CoreWeave Serverless Inference | `COREWEAVE_API_KEY` | Yes | No |
| `coreweave_deployment` | CoreWeave dedicated gateway | `COREWEAVE_API_KEY` | Model | No |
| `bentoml` | User-deployed BentoML/vLLM service | deployment-specific | Model | No |
| `lambda_vllm` | Secured vLLM on a Lambda GPU VM | deployment-specific | Yes | No |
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
| SageMaker | `sagemaker.yaml` | set endpoint/model and configure the AWS credential chain |
| Azure ML | `azure-ml.yaml` | set scoring URI/model and `AZUREML_ENDPOINT_CREDENTIAL` |
| Vertex custom endpoint | `vertex-endpoint.yaml` | set project/endpoint/model and configure ADC |
| RunPod Serverless | `runpod.yaml` | set endpoint/model and `RUNPOD_API_KEY` |
| Modal | `modal.yaml` | set deployment URL and Modal proxy-token environments |
| Baseten | `baseten.yaml` | set model and `BASETEN_API_KEY` |
| HF Inference Endpoint | `huggingface-endpoint.yaml` | set endpoint/model and `HF_TOKEN` |
| CoreWeave | `coreweave.yaml` | set model and `COREWEAVE_API_KEY` |
| BentoML | `bentoml.yaml` | set deployment URL/model and its bearer-key environment |
| Lambda GPU VM | `lambda-vllm.yaml` | expose vLLM through authenticated HTTPS |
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

SageMaker uses the same credential chain and calls `InvokeEndpoint`; it does
not pretend that SageMaker is an ordinary OpenAI URL. The deployed LMI/vLLM
container must accept and return the OpenAI chat schema. `target_model` and
`inference_component` select multi-model or inference-component deployments.

Azure ML calls the exact generated scoring URI rather than appending an
OpenAI path. Endpoint keys, AML tokens, and Entra tokens are all supplied
through `credential_env` and sent using Azure ML's bearer contract. Set
`deployment` when traffic must target one named deployment.

Vertex custom endpoints use native OAuth/ADC. `mode: raw_predict` derives the
standard endpoint URL from project, location, and endpoint ID. The pre-GA
arbitrary-route path is available only with `mode: invoke` and an explicit
dedicated `endpoint_url` ending in the deployment's `/invoke/v1` prefix.

GPU platforms with deployment-specific hostnames intentionally require
`base_url`; RADAR cannot infer a private deployment URL from an API key.
RunPod's base is
`https://api.runpod.ai/v2/<endpoint-id>/openai/v1`. Modal, dedicated Baseten,
HF Inference Endpoints, CoreWeave gateways, BentoML, and VM-hosted vLLM use the
HTTPS URL returned by their deployment tooling.

For gateways requiring headers other than bearer authorization, map header
names to environment variables. Literal header values remain invalid:

```yaml
backend:
  type: modal
  model: my-model
  base_url: https://my-deployment.modal.direct/v1
  api_key_env: null
  extra_headers_env:
    Modal-Key: MODAL_TOKEN_ID
    Modal-Secret: MODAL_TOKEN_SECRET
```

RADAR rejects reserved transport/auth headers in `extra_headers_env`; use
`api_key_env` for bearer authorization. Standard Vertex endpoints, Azure ML,
and SageMaker use their native adapters because their signing, URLs, or
payload transport are not portable OpenAI HTTP.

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
# Retry only unfinished jobs after interruption.
radar collect examples/inference/anthropic.yaml --resume
```

Configuration is strict and non-executable. Secrets are resolved from named
environment variables only at request time and are never written to summaries
or CSV files. Non-local HTTP endpoints require HTTPS; URL user information,
queries, and fragments are rejected. Responses are streamed with a 16 MiB
limit, provider response bodies are not copied into errors, and transient
retries are bounded. Response text is omitted unless
`collection.include_response_text: true` is explicit.

Every attempt writes an append-safe owner-only checkpoint that binds the
package version, configuration digest, exact prompt-file digest, job count,
and response policy. On interruption it remains available for `--resume`.
Success atomically publishes the ordered CSV plus a private sanitized manifest
with exact input/output digests, generation settings, signal choices, and
resume counts. The checkpoint is removed unless `--keep-checkpoint` is used.
Outputs and manifests are never overwritten.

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
