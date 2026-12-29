from __future__ import annotations

import json

from radar.cli import main
from radar.inference.providers import OPENAI_COMPATIBLE_PRESETS, provider_catalog


def test_provider_catalog_covers_native_and_gpu_protocols(capsys) -> None:
    records = provider_catalog()
    types = {item["type"] for item in records}
    assert len(types) == len(records)
    assert {item["deployment"] for item in records} == {
        "hosted_api",
        "managed_endpoint",
        "self_hosted",
        "local_model",
    }
    assert {
        "anthropic",
        "azure_openai",
        "bedrock",
        "gemini",
        "vertex_ai",
        "transformers",
        "openai",
        "openrouter",
        "together",
        "fireworks",
        "groq",
        "deepseek",
        "mistral",
        "xai",
        "nvidia_nim",
        "huggingface",
        "vllm",
        "sglang",
        "tgi",
        "ollama",
        "lm_studio",
        "runpod",
        "modal",
        "baseten",
        "huggingface_endpoint",
        "coreweave",
        "bentoml",
        "lambda_vllm",
        "sagemaker",
        "azure_ml",
        "vertex_endpoint",
        "databricks",
        "azure_ai_foundry",
        "cloudflare_workers_ai",
        "snowflake_cortex",
        "llama_cpp",
        "localai",
        "tensorrt_llm",
        "ray_serve",
        "kserve",
        "litellm",
        "nvidia_nim_local",
        "mlx_lm",
    } <= types
    assert OPENAI_COMPATIBLE_PRESETS["vllm"].self_hosted
    assert OPENAI_COMPATIBLE_PRESETS["together"].default_base_url == "https://api.together.ai/v1"
    assert OPENAI_COMPATIBLE_PRESETS["groq"].token_logprobs == "no"  # noqa: S105
    assert OPENAI_COMPATIBLE_PRESETS["perplexity"].seed_supported is False
    assert OPENAI_COMPATIBLE_PRESETS["kserve"].deployment == "self_hosted"
    assert OPENAI_COMPATIBLE_PRESETS["kserve"].air_gapped
    assert OPENAI_COMPATIBLE_PRESETS["databricks"].deployment == "managed_endpoint"

    assert main(["providers"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "radar-provider-catalog-v2"
    assert {item["type"] for item in payload["providers"]} == types

    assert main(["providers", "--deployment", "local_model"]) == 0
    filtered = json.loads(capsys.readouterr().out)
    assert [item["type"] for item in filtered["providers"]] == ["transformers"]
