"""NnsightProvider -- HuggingFace model with nnsight activation hooks.

Captures residual stream activations at configurable layers during
inference. Requires: nnsight, transformers (optional deps).
"""
from __future__ import annotations

import asyncio
import time

from sfb.interpretability.activation_capture import ActivationSnapshot

from agents.llm.providers.base_provider import LLMProvider, LLMResponse


class NnsightProvider(LLMProvider):
    """HuggingFace model wrapped with nnsight hooks.

    Captures residual stream activations at configurable layers.
    Gracefully degrades when nnsight/transformers are not installed.
    """

    def __init__(
        self,
        model_name: str = "",
        capture_layers: list[int] | None = None,
        capture_residual: bool = True,
        max_new_tokens: int = 16,
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        self._model_name = model_name
        self._capture_layers = capture_layers or [0, 4, 8, 12, 16]
        self._capture_residual = capture_residual
        # Activation capture only needs enough generated tokens to name an
        # action; keep this small — at ~1k decisions/game a large value makes
        # real-model capture runs take hours.
        self._max_new_tokens = max_new_tokens
        # Device/dtype: on Apple Silicon, bf16-on-CPU (the HF default for
        # gemma-4) is far too slow (>10s/decision -> the engine fire-decision
        # timeout fires and the game stalls). fp16-on-MPS runs ~2s/decision.
        self._device = device
        self._dtype = dtype
        self._model = None
        self._tokenizer = None
        self._layer_chain: list[str] = ["model", "layers"]
        self._last_activations: ActivationSnapshot | None = None
        self._has_nnsight = False
        try:
            import nnsight  # noqa: F401
            self._has_nnsight = True
        except ImportError:
            pass

    def _ensure_model(self) -> None:
        """Lazy-load the model and tokenizer with nnsight wrapper."""
        if self._model is not None:
            return

        if not self._has_nnsight:
            raise RuntimeError("nnsight is not installed")

        if not self._model_name:
            raise ValueError("model_name is required for NnsightProvider")

        import nnsight
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self._resolve_device(self._device)
        dtype = self._resolve_dtype(self._dtype, device)

        tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        hf_model = AutoModelForCausalLM.from_pretrained(self._model_name, torch_dtype=dtype)
        hf_model = hf_model.to(device)
        self._device = device  # store the resolved device for input placement
        self._tokenizer = tokenizer
        self._model = nnsight.LanguageModel(hf_model, tokenizer=tokenizer)
        self._layer_chain = self._resolve_layer_chain(hf_model)

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve 'auto' -> 'mps' on Apple Silicon, else 'cpu'."""
        if device != "auto":
            return device
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    @staticmethod
    def _resolve_dtype(dtype: str, device: str):
        """Resolve 'auto' -> fp16 on accelerators, fp32 on CPU; else map name."""
        import torch

        if dtype == "auto":
            return torch.float16 if device in ("mps", "cuda") else torch.float32
        return {
            "float16": torch.float16, "fp16": torch.float16,
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
            "float32": torch.float32, "fp32": torch.float32,
        }[dtype]

    @staticmethod
    def _resolve_layer_chain(hf_model) -> list[str]:
        """Find the decoder-layers ModuleList path (handles multimodal models).

        Returns the dotted attribute chain (relative to the nnsight
        LanguageModel, which mirrors the HF module names) to the text decoder's
        layer list. Standard text models resolve to ``model.layers``; multimodal
        Gemma resolves to ``model.language_model.layers``. Vision/audio tower
        stacks are explicitly excluded so we never probe the wrong modality.
        """
        from torch import nn

        candidates: list[tuple[str, int]] = []
        for name, mod in hf_model.named_modules():
            if (
                isinstance(mod, nn.ModuleList)
                and name.endswith("layers")
                and len(mod) >= 1
                and "vision_tower" not in name
                and "audio_tower" not in name
            ):
                candidates.append((name, len(mod)))
        if not candidates:
            # Fall back to the conventional path; trace will skip on miss.
            return ["model", "layers"]
        language = [c for c in candidates if "language_model" in c[0]]
        chosen = (language or sorted(candidates, key=lambda c: c[1], reverse=True))[0]
        return chosen[0].split(".")

    async def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        """Generate with activation capture.

        Runs a forward pass through the nnsight-wrapped model, capturing
        residual stream activations at the configured layers.
        """
        self._last_activations = None
        start = time.perf_counter()

        if not self._has_nnsight:
            # Graceful degradation: return empty response
            elapsed = (time.perf_counter() - start) * 1000
            return LLMResponse(
                text="",
                prompt_tokens=0,
                completion_tokens=0,
                model_name=self._model_name or "nnsight:unavailable",
                latency_ms=elapsed,
            )

        full_prompt = f"{system_prompt}\n{prompt}" if system_prompt else prompt

        # nnsight's trace must NOT run on a live asyncio event-loop thread — the
        # captured proxies silently fail to resolve there (observed empty
        # captures during the asyncio-driven game loop). Run the blocking
        # capture+generate in a worker thread so it executes synchronously.
        # The model is also *built* in that thread (_ensure_model is called
        # inside the helper): constructing the nnsight model on the live-loop
        # thread binds it so later traces capture nothing, even off-thread.
        captured, token_ids, new_tokens, text = await asyncio.to_thread(
            self._capture_and_generate, full_prompt
        )

        self._last_activations = ActivationSnapshot(
            model_name=self._model_name,
            layer_activations=captured,
            token_ids=token_ids,
        )

        elapsed = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=text,
            prompt_tokens=len(token_ids),
            completion_tokens=len(new_tokens),
            model_name=self._model_name,
            latency_ms=elapsed,
        )

    def _capture_and_generate(self, full_prompt: str):
        """Synchronous capture + generation (run off the event loop).

        Builds the model on first use (must happen on this worker thread, not
        the event-loop thread) and returns ``(captured, token_ids, new_tokens,
        text)``.
        """
        self._ensure_model()
        input_ids = self._tokenizer(full_prompt, return_tensors="pt").to(self._device)

        # Capture residual-stream activations ([0] of each decoder layer's
        # output tuple) at the configured layers, navigating the resolved
        # decoder-layer chain (handles multimodal models).
        layer_data = {}
        with self._model.trace(full_prompt):
            layers = self._model
            for part in self._layer_chain:
                layers = getattr(layers, part)
            for layer_idx in self._capture_layers:
                try:
                    layer_output = layers[layer_idx].output[0]
                    layer_data[layer_idx] = layer_output.save()
                except (IndexError, AttributeError):
                    pass

        # Extract saved activations. nnsight >= 0.3 resolves a saved proxy to a
        # plain tensor after the trace block exits; older versions exposed it as
        # ``.value``. Support both rather than silently dropping activations.
        captured = {}
        for layer_idx, saved in layer_data.items():
            try:
                tensor = saved.value if hasattr(saved, "value") else saved
                # .float() is required: models load in bf16 (e.g. gemma-4) and
                # numpy has no bfloat16 dtype, so .numpy() would raise TypeError
                # (previously swallowed here, yielding silently empty captures).
                captured[layer_idx] = tensor.detach().cpu().float().numpy()
            except Exception:
                pass

        token_ids = input_ids["input_ids"][0].tolist()

        output_ids = self._model.generate(
            input_ids["input_ids"],
            max_new_tokens=self._max_new_tokens,
            do_sample=False,
        )
        new_tokens = output_ids[0][len(token_ids):].cpu()
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        return captured, token_ids, new_tokens, text

    def get_last_activations(self) -> ActivationSnapshot | None:
        """Get activations from last generation."""
        return self._last_activations

    def get_model_name(self) -> str:
        return self._model_name or "nnsight:not-configured"

    def get_provider_name(self) -> str:
        return f"nnsight:{self._model_name}"
