# Inference Collection Examples

These validation-tested configurations demonstrate the opt-in collection
layer. They contain no credentials, organization endpoints, private data, or
model weights.

| File | Integration | Signal |
|---|---|---|
| `openai-compatible.yaml` | Explicit compatible endpoint | token probability |
| `azure-openai.yaml` | Native Azure deployment | token probability |
| `anthropic.yaml` | Native Anthropic Messages | verbalized confidence |
| `gemini.yaml` | Gemini Developer API | token probability |
| `vertex-ai.yaml` | Vertex AI with ADC or access token | token probability |
| `bedrock.yaml` | Bedrock Converse with AWS credential chain | verbalized confidence |
| `sagemaker.yaml` | SageMaker vLLM/LMI with AWS credential chain | verbalized confidence |
| `azure-ml.yaml` | Azure ML online endpoint | verbalized confidence |
| `vertex-endpoint.yaml` | Vertex custom vLLM endpoint | verbalized confidence |
| `runpod.yaml` | RunPod Serverless vLLM | token probability |
| `modal.yaml` | Modal vLLM with proxy headers | verbalized confidence |
| `baseten.yaml` | Baseten Model API | verbalized confidence |
| `huggingface-endpoint.yaml` | Dedicated HF Inference Endpoint | verbalized confidence |
| `coreweave.yaml` | CoreWeave Serverless | token probability |
| `bentoml.yaml` | User-deployed BentoML/vLLM | verbalized confidence |
| `lambda-vllm.yaml` | Secured vLLM on a Lambda GPU VM | token probability |
| `databricks.yaml` | Databricks Model Serving | verbalized confidence |
| `azure-ai-foundry.yaml` | Microsoft Foundry `/openai/v1` endpoint | verbalized confidence |
| `private-kubernetes.yaml` | Private KServe/vLLM service | verbalized confidence |
| `openrouter.yaml` | Hosted provider preset | verbalized confidence |
| `vllm.yaml` | Local GPU server preset | token probability |
| `transformers.yaml` | Local model and hidden states | token probability |

Install the required extra, replace model/project/endpoint placeholders, set
the documented runtime credential, and collect:

```bash
python -m pip install \
  "radar-calibration[providers] @ https://github.com/Bhartendu-Kumar/RADAR/releases/download/v0.6.0/radar_calibration-0.6.0-py3-none-any.whl"
export ANTHROPIC_API_KEY='...'
radar doctor examples/inference/anthropic.yaml
radar collect examples/inference/anthropic.yaml
```

`prompts-confidence.jsonl` demonstrates the strict response contract required
by `verbalized_confidence`: one JSON object with a numeric `confidence` in
`[0, 1]`, with no markdown or surrounding text. Production prompts should
also define the task and correctness criterion precisely.

For a custom compatible endpoint, edit `openai-compatible.yaml`. Use HTTPS for
remote endpoints; plain HTTP is accepted only for loopback hosts. For RunPod,
Modal, Baseten, or a private gateway, set its deployment-specific compatible
base URL and the name of the environment variable holding its API key.

For local Transformers, install `.[transformers]` and replace the local model
path. Downloads are disabled in the example. Set `local_files_only: false`
explicitly to permit Hugging Face resolution; use `HF_TOKEN` for a gated
model.

`private-kubernetes.yaml` is the only public example that opts into non-local
cleartext HTTP. It is for a physically isolated, trusted cluster without TLS
termination and deliberately configures no credential or custom header.
Prefer an internal HTTPS ingress whenever available. The same compatible
contract covers Docker/Podman, bare-metal, VM, Slurm, Ray Serve, KServe,
TensorRT-LLM, LocalAI, llama.cpp, self-hosted NVIDIA NIM, and MLX-LM.

Commands write distinct files under ignored `runs/inference/` with owner-only
permissions on POSIX and refuse to overwrite them. Public examples omit
response text. Interrupted work leaves a private checkpoint and can continue
with `radar collect CONFIG --resume`; success also writes a sanitized manifest.
Add labels independently and construct prompt-disjoint repair, adoption,
optional policy, and audit tables before running the RADAR statistical
workflow.
