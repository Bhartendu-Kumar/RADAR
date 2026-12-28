# Inference Collection Examples

These configurations demonstrate the opt-in collection layer. They do not
contain credentials, endpoints tied to an organization, private data, or model
weights.

## OpenAI-compatible endpoint

Install the extra, set the runtime key, and run:

```bash
python -m pip install -e '.[openai-compatible]'
export OPENAI_API_KEY='...'
radar collect examples/inference/openai-compatible.yaml
```

For a local compatible server, change `base_url` and set `api_key_env: null`.
The server must support chat-completions token log probabilities for the
configured token score and features.

## Local Transformers model

Install the extra and replace `/path/to/local/safetensors-model`:

```bash
python -m pip install -e '.[transformers]'
radar collect examples/inference/transformers.yaml
```

The example does not download a model. To allow Hugging Face file resolution,
set `local_files_only: false` explicitly; use `HF_TOKEN` for a gated model.

The commands write distinct files under the ignored `runs/inference/`
directory with owner-only permissions on POSIX and refuse to overwrite them.
Add labels independently and construct prompt-disjoint repair, adoption, and
audit tables before running the RADAR statistical workflow.
