# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4-Exp loop (weight-reuse recursion) model.

A loop checkpoint stores one weight group per *physical* decoder layer but
executes the middle block ``loop_repeats`` times, e.g.

    physical:  0..19 -> 20..23 -> 20..23 -> 24..47
    virtual:   0..19 -> 20..23 -> 24..27 -> 28..51

The model therefore builds one decoder layer (and one attention/GDN state
owner) per virtual slot, which keeps ``static_forward_context`` prefixes and
cache specs unique, while the repeated slots share the ``nn.Parameter``
objects of their canonical (lowest-index) occurrence. Since
``AutoWeightsLoader._load_param`` copies into the parameter in place and
``named_parameters()`` de-duplicates by identity, the shared parameters behave
exactly like a 48-group checkpoint throughout weight loading.

Checkpoint weights are addressed by physical layer id; ``load_weights`` shifts
them onto the canonical virtual id before the stock QSA cache-scale remapping
runs.

Weight quantization finalizes parameters per module in
``process_weights_after_loading`` and may replace the parameter objects (for
example, online FP8 requantization). That breaks the pre-load tie, so the
top-level model re-runs it from vLLM's model-level post-load hook, after every
per-module quant method has finished.
"""

import json
import re
from collections.abc import Iterable
from pathlib import Path

import torch

from vllm.config import VllmConfig

from .model import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpModel,
)

_LAYER_KEY = re.compile(r"^layers\.(\d+)\.(.+)$")


def _expand_loop_quant_ignored_layers(
    quant_config,
    prefix: str,
    loop_plan: list[int],
) -> None:
    """Mirror layer-scoped quantization exceptions onto every virtual slot.

    A quantized checkpoint describes its ``modules_to_not_convert`` in terms
    of physical layer ids (0..num_hidden_layers-1). The loop model executes
    more slots, so entries such as ``...layers.48.mlp.shared_expert.down_proj``
    would otherwise not match and an unquantized checkpoint tensor would be
    sent through the block-quantized method. Expand every physical entry to
    all virtual slots that execute it.
    """
    ignored_layers = getattr(quant_config, "ignored_layers", None)
    if not ignored_layers:
        return
    root = f"{prefix}.layers." if prefix else "layers."
    virtual_ids_by_physical: dict[int, list[int]] = {}
    for virtual_id, physical_id in enumerate(loop_plan):
        virtual_ids_by_physical.setdefault(physical_id, []).append(virtual_id)

    existing = set(ignored_layers)
    additions: list[str] = []
    for name in ignored_layers:
        if not name.startswith(root):
            continue
        physical_str, sep, suffix = name[len(root):].partition(".")
        if not sep or not physical_str.isdigit():
            continue
        for virtual_id in virtual_ids_by_physical.get(int(physical_str), ()):
            candidate = f"{root}{virtual_id}.{suffix}"
            if candidate not in existing:
                existing.add(candidate)
                additions.append(candidate)
    ignored_layers.extend(additions)


def _exclude_unquantized_ple_from_quant_config(
    quant_config,
    model_path: str,
    prefix: str,
    ple_layer_ids: Iterable[int],
) -> None:
    """Keep the PLE n-gram table unquantized when the checkpoint stores it BF16.

    An FP8 export can list ``ple.ple_embedding.ngram_embedding`` in
    ``quantization_config.modules_to_convert`` while serializing the table in
    the model dtype, without the global ``weight_scale`` the FP8 PLE method
    requires. Such a table is unquantized in practice, so mirror it into the
    ``modules_to_not_convert`` ignore list before the decoder layers pick
    their PLE method.
    """
    ignored_layers = getattr(quant_config, "ignored_layers", None)
    get_name = getattr(quant_config, "get_name", None)
    if not ignored_layers or get_name is None or get_name() != "fp8":
        return
    index_path = Path(model_path) / "model.safetensors.index.json"
    if not index_path.is_file():
        return
    weight_map = json.loads(index_path.read_text())["weight_map"]
    ple_root = ".ple.ple_embedding.ngram_embedding."
    if not any(ple_root in name for name in weight_map):
        return
    if any(ple_root in name and "scale" in name for name in weight_map):
        return
    layer_root = f"{prefix}.layers" if prefix else "layers"
    existing = set(ignored_layers)
    for one_based_id in sorted(set(ple_layer_ids)):
        candidate = f"{layer_root}.{one_based_id - 1}{ple_root[:-1]}"
        if candidate not in existing:
            existing.add(candidate)
            ignored_layers.append(candidate)


class Qwen4ExpLoopModel(Qwen4ExpModel):
    """Qwen4-Exp decoder stack with loop (weight-reuse) execution."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_text_config
        loop_plan = self._validate_loop_plan(config)
        quant_config = getattr(vllm_config, "quant_config", None)
        _expand_loop_quant_ignored_layers(quant_config, prefix, loop_plan)
        _exclude_unquantized_ple_from_quant_config(
            quant_config,
            vllm_config.model_config.model,
            prefix,
            getattr(config, "ple_layer_ids", None) or (),
        )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._loop_plan = loop_plan
        self._physical_to_virtual = self._build_physical_to_virtual(loop_plan)
        self._tie_repeated_layer_parameters()
        self._apply_loop_residual_scaling(config)

    @staticmethod
    def _validate_loop_plan(config) -> list[int]:
        loop_plan = list(getattr(config, "loop_plan", None) or ())
        if not loop_plan:
            raise ValueError(
                "Qwen4ExpLoopModel requires a text config exposing `loop_plan`"
            )
        num_hidden_layers = int(config.num_hidden_layers)
        if len(loop_plan) != len(config.layer_types):
            raise ValueError(
                f"`loop_plan` has {len(loop_plan)} entries but `layer_types` has "
                f"{len(config.layer_types)}"
            )
        if sorted(set(loop_plan)) != list(range(num_hidden_layers)):
            raise ValueError(
                "`loop_plan` must cover every physical layer exactly once or "
                f"more, got {sorted(set(loop_plan))} for "
                f"{num_hidden_layers} layers"
            )
        return loop_plan

    @staticmethod
    def _build_physical_to_virtual(loop_plan: list[int]) -> dict[int, int]:
        """Canonical virtual slot (first occurrence) of each physical layer."""
        mapping: dict[int, int] = {}
        for virtual_id, physical_id in enumerate(loop_plan):
            mapping.setdefault(physical_id, virtual_id)
        return mapping

    def _tie_repeated_layer_parameters(self) -> None:
        for virtual_id, physical_id in enumerate(self._loop_plan):
            canonical_id = self._physical_to_virtual[physical_id]
            if canonical_id != virtual_id:
                self._tie_layer_to(virtual_id, canonical_id)

    def _tie_layer_to(self, virtual_id: int, canonical_id: int) -> None:
        """Alias every parameter of ``virtual_id`` to ``canonical_id``.

        Only parameters are tied. Buffers keep one allocation per virtual
        layer: they are scratch or per-slot state (e.g.
        ``topk_indices_buffer``), not weights.
        """
        layer = self.layers[virtual_id]
        canonical_layer = self.layers[canonical_id]
        canonical_modules = dict(canonical_layer.named_modules())
        for module_name, module in layer.named_modules():
            canonical_module = canonical_modules.get(module_name)
            if canonical_module is None or type(module) is not type(canonical_module):
                raise ValueError(
                    f"Layer {virtual_id} does not mirror layer {canonical_id} at "
                    f"`{module_name or '<root>'}`"
                )
            for param_name, _ in module.named_parameters(recurse=False):
                setattr(
                    module,
                    param_name,
                    getattr(canonical_module, param_name),
                )

    def _apply_loop_residual_scaling(self, config) -> None:
        """Scale loop-span residual writes by ``1 / loop_repeats``.

        Only the virtual slots that execute inside the repeated block scale
        their attention/GDN and MoE branch outputs; prelude and coda layers
        keep an effective ratio of 1.
        """
        if not getattr(config, "loop_residual_scaling", False):
            return
        repeats = int(config.loop_repeats)
        span_start = int(config.loop_prelude)
        span_stop = span_start + int(config.loop_block_len) * repeats
        residual_scale = 1.0 / repeats
        for virtual_id in range(span_start, span_stop):
            layer = self.layers[virtual_id]
            if isinstance(layer, Qwen4ExpDecoderLayer):
                layer.residual_scale = residual_scale

    def retie_repeated_layer_parameters(self) -> None:
        """Re-alias repeated-layer parameters after post-load processing.

        Quantization methods (e.g. online FP8) replace parameter objects in
        their per-module ``process_weights_after_loading``; re-running the tie
        restores one shared parameter set per physical layer. Identical
        weights quantize to identical parameters, so this only frees the
        duplicate copies.
        """
        self._tie_repeated_layer_parameters()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._shift_to_canonical_layers(weights))

    def _shift_to_canonical_layers(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Rename physical layer ids to their canonical virtual slot."""
        for name, weight in weights:
            match = _LAYER_KEY.match(name)
            if match is None:
                yield name, weight
                continue
            physical_id = int(match.group(1))
            try:
                canonical_id = self._physical_to_virtual[physical_id]
            except KeyError as exc:
                raise ValueError(
                    f"Checkpoint layer {physical_id} is not part of the loop plan"
                ) from exc
            yield f"layers.{canonical_id}.{match.group(2)}", weight


class Qwen4ExpLoopForCausalLM(Qwen4ExpForCausalLM):
    _model_cls = Qwen4ExpLoopModel

    def process_weights_after_loading(self) -> None:
        """Model-level hook: runs after vLLM's per-module quant finalizers."""
        self.model.retie_repeated_layer_parameters()


class Qwen4ExpLoopForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    _language_model_cls = Qwen4ExpLoopForCausalLM

    def process_weights_after_loading(self) -> None:
        """Model-level hook: runs after vLLM's per-module quant finalizers."""
        self.language_model.process_weights_after_loading()


__all__ = [
    "Qwen4ExpLoopForCausalLM",
    "Qwen4ExpLoopForConditionalGeneration",
    "Qwen4ExpLoopModel",
]
