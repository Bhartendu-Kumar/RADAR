"""Local Hugging Face Transformers adapter with optional hidden-state capture."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

from radar.errors import InferenceError, ValidationError
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest

_TORCH_GENERATION_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class TransformersConfig:
    """Safe local-model loading and feature-capture settings."""

    model: str
    revision: str | None = None
    device: str = "auto"
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    local_files_only: bool = True
    use_chat_template: bool = True
    capture_hidden_state: bool = False
    hidden_state_layer: int = -1
    hidden_state_pooling: Literal["mean_generated", "last_generated"] = "mean_generated"

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("backend.model must be a nonempty model ID or path")
        if self.revision is not None and (
            not isinstance(self.revision, str) or not self.revision.strip()
        ):
            raise ValidationError("backend.revision must be a nonempty string or null")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValidationError("backend.device must be a nonempty string")
        if self.dtype not in {"auto", "float32", "float16", "bfloat16"}:
            raise ValidationError("backend.dtype must be auto, float32, float16, or bfloat16")
        for value, name in (
            (self.local_files_only, "backend.local_files_only"),
            (self.use_chat_template, "backend.use_chat_template"),
            (self.capture_hidden_state, "backend.capture_hidden_state"),
        ):
            if not isinstance(value, bool):
                raise ValidationError(f"{name} must be Boolean")
        if isinstance(self.hidden_state_layer, bool) or not isinstance(
            self.hidden_state_layer, int
        ):
            raise ValidationError("backend.hidden_state_layer must be an integer")
        if self.hidden_state_pooling not in {"mean_generated", "last_generated"}:
            raise ValidationError(
                "backend.hidden_state_pooling must be mean_generated or last_generated"
            )


def _numpy_token_statistics(logits: np.ndarray, token_id: int) -> tuple[float, float, float]:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise InferenceError("transformers backend returned invalid token logits")
    if not 0 <= token_id < len(values):
        raise InferenceError("generated token ID is outside the model vocabulary")
    shifted = values - float(np.max(values))
    exponentials = np.exp(shifted)
    probabilities = exponentials / float(np.sum(exponentials))
    log_probabilities = shifted - float(np.log(np.sum(exponentials)))
    logprob = float(log_probabilities[token_id])
    entropy = float(-np.sum(probabilities * log_probabilities))
    top_two = np.partition(probabilities, -2)[-2:]
    margin = float(np.max(top_two) - np.min(top_two))
    return logprob, entropy, margin


class TransformersBackend:
    """Run one local causal language model without importing provider SDKs."""

    def __init__(
        self,
        config: TransformersConfig,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        if (model is None) != (tokenizer is None):
            raise ValidationError("preloaded model and tokenizer must be supplied together")
        try:
            import torch
        except ImportError as exc:
            raise InferenceError(
                "Transformers inference requires 'radar-calibration[transformers]'"
            ) from exc
        self.config = config
        self._torch = torch if torch_module is None else torch_module
        if model is None:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise InferenceError(
                    "Transformers inference requires 'radar-calibration[transformers]'"
                ) from exc
            loading: dict[str, Any] = {
                "local_files_only": config.local_files_only,
                "trust_remote_code": False,
            }
            if config.revision is not None:
                loading["revision"] = config.revision
            tokenizer = AutoTokenizer.from_pretrained(config.model, **loading)
            model_loading = {
                **loading,
                "use_safetensors": True,
                "torch_dtype": (
                    "auto" if config.dtype == "auto" else getattr(self._torch, config.dtype)
                ),
            }
            model = cast(
                Any,
                AutoModelForCausalLM.from_pretrained(config.model, **model_loading),
            )
        if model is None or tokenizer is None:
            raise InferenceError("model and tokenizer initialization failed")
        self._model = model
        self._tokenizer = tokenizer
        self._device = self._resolve_device(config.device)
        self._model.to(self._device)
        self._model.eval()
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return "transformers"

    def _resolve_device(self, requested: str) -> str:
        if requested != "auto":
            return requested
        if self._torch.cuda.is_available():
            return "cuda"
        mps = getattr(self._torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    def _format_prompt(self, request: InferenceRequest) -> tuple[str, bool]:
        plain = (
            request.prompt
            if request.system_prompt is None
            else f"{request.system_prompt}\n\n{request.prompt}"
        )
        messages: list[dict[str, str]] = []
        if request.system_prompt is not None:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        apply_template = getattr(self._tokenizer, "apply_chat_template", None)
        if self.config.use_chat_template and callable(apply_template):
            try:
                rendered = apply_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except ValueError as exc:
                if getattr(self._tokenizer, "chat_template", None) is None:
                    return plain, False
                raise InferenceError(
                    "tokenizer chat template failed; set backend.use_chat_template "
                    "to false to use plain text"
                ) from exc
            if not isinstance(rendered, str) or not rendered:
                raise InferenceError("tokenizer chat template returned invalid text")
            return rendered, True
        return plain, False

    def _generate_with_seed(
        self,
        inputs: dict[str, Any],
        generation: dict[str, Any],
        seed: int | None,
    ) -> Any:
        with _TORCH_GENERATION_LOCK:
            if seed is None:
                return self._model.generate(**inputs, **generation)
            cpu_state = self._torch.random.get_rng_state()
            accelerator_state = None
            try:
                self._torch.random.default_generator.manual_seed(seed)
                if self._device.startswith("cuda"):
                    accelerator_state = self._torch.cuda.get_rng_state(self._device)
                    with self._torch.cuda.device(self._device):
                        self._torch.cuda.manual_seed(seed)
                elif self._device.startswith("mps"):
                    accelerator_state = self._torch.mps.get_rng_state()
                    self._torch.mps.manual_seed(seed)
                return self._model.generate(**inputs, **generation)
            finally:
                self._torch.random.set_rng_state(cpu_state)
                if self._device.startswith("cuda") and accelerator_state is not None:
                    self._torch.cuda.set_rng_state(accelerator_state, self._device)
                elif self._device.startswith("mps") and accelerator_state is not None:
                    self._torch.mps.set_rng_state(accelerator_state)

    def _hidden_state(self, sequence: Any, input_length: int, generated_count: int) -> Any:
        with self._torch.inference_mode():
            result = self._model(
                input_ids=sequence,
                attention_mask=self._torch.ones_like(sequence),
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        hidden_states = getattr(result, "hidden_states", None)
        if not isinstance(hidden_states, (tuple, list)) or not hidden_states:
            raise InferenceError("model did not return requested hidden states")
        try:
            selected = hidden_states[self.config.hidden_state_layer][
                0,
                input_length : input_length + generated_count,
                :,
            ]
        except (IndexError, TypeError) as exc:
            raise InferenceError("hidden_state_layer is outside the model output") from exc
        if int(selected.shape[0]) != generated_count:
            raise InferenceError("model returned incomplete generated-token hidden states")
        if self.config.hidden_state_pooling == "mean_generated":
            pooled = selected.mean(dim=0)
        else:
            pooled = selected[-1]
        return pooled.detach().float().cpu().numpy()

    def _generate_sync(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        rendered, used_chat_template = self._format_prompt(request)
        encoded = self._tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=not used_chat_template,
        )
        if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
            raise InferenceError("tokenizer did not return input_ids")
        inputs = {name: tensor.to(self._device) for name, tensor in encoded.items()}
        input_ids = inputs["input_ids"]
        if len(input_ids.shape) != 2 or int(input_ids.shape[0]) != 1:
            raise InferenceError("tokenizer must return one two-dimensional input batch")
        input_length = int(input_ids.shape[1])
        generation: dict[str, Any] = {
            "max_new_tokens": config.max_new_tokens,
            "return_dict_in_generate": True,
            "output_logits": True,
            "do_sample": config.temperature > 0.0,
        }
        if config.temperature > 0.0:
            generation["temperature"] = config.temperature
            generation["top_p"] = config.top_p
        if config.stop:
            raise InferenceError(
                "string stop sequences are not portable in Transformers; "
                "use model EOS settings or a custom adapter"
            )
        with self._torch.inference_mode():
            result = self._generate_with_seed(inputs, generation, config.seed)
        sequences = getattr(result, "sequences", None)
        logits = getattr(result, "logits", None)
        if sequences is None or not isinstance(logits, (tuple, list)):
            raise InferenceError("model.generate did not return sequences and token logits")
        generated_ids = sequences[0, input_length:]
        generated_count = int(generated_ids.shape[0])
        if generated_count == 0 or len(logits) != generated_count:
            raise InferenceError("model returned no generation or misaligned token logits")
        token_logprobs: list[float] = []
        entropies: list[float] = []
        margins: list[float] = []
        for token_logits, token_id in zip(logits, generated_ids, strict=True):
            row = token_logits[0].detach().float().cpu().numpy()
            logprob, entropy, margin = _numpy_token_statistics(row, int(token_id))
            token_logprobs.append(logprob)
            entropies.append(entropy)
            margins.append(margin)
        text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        if not isinstance(text, str):
            raise InferenceError("tokenizer.decode did not return text")
        hidden = (
            self._hidden_state(sequences, input_length, generated_count)
            if self.config.capture_hidden_state
            else None
        )
        return InferenceOutput(
            text=text,
            token_logprobs=tuple(token_logprobs),
            token_entropy_lower_bounds=tuple(entropies),
            token_probability_margins=tuple(margins),
            hidden_state=hidden,
        )

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        async with self._lock:
            worker = asyncio.create_task(asyncio.to_thread(self._generate_sync, request, config))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError as cancelled:
                try:
                    await asyncio.shield(worker)
                except Exception as exc:
                    raise cancelled from exc
                raise

    async def close(self) -> None:
        async with self._lock:
            return None
