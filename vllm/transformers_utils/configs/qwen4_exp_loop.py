# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Config classes for Qwen4-Exp loop (weight-reuse recursion) checkpoints.

A loop checkpoint stores one weight group per *physical* decoder layer but
executes the middle block several times, so the number of *virtual* execution
slots (and cache owners) is larger than ``num_hidden_layers``:

    prelude = layers[0 : loop_prelude]                                  (once)
    loop    = layers[loop_prelude : loop_prelude + loop_block_len]  (x loop_repeats)
    coda    = layers[loop_prelude + loop_block_len : num_hidden_layers] (once)

``config.json`` already serializes ``layer_types`` with one entry per virtual
slot, which stock :class:`~transformers.Qwen4ExpTextConfig` rejects because it
requires ``len(layer_types) == num_hidden_layers``. These subclasses mirror the
checkpoint's own ``configuration_loop.py`` semantics while using the
Transformers 5.x ``sub_configs_defaults`` / ``SubConfigSpec`` schema, so vLLM
can parse the config without ``trust_remote_code``.
"""

from huggingface_hub.dataclasses import strict
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig
from transformers.configuration_utils import (
    ALLOWED_ATTN_LAYER_TYPES,
    SubConfigSpec,
    remap_legacy_layer_types,
)


@strict
class Qwen4ExpLoopTextConfig(Qwen4ExpTextConfig):
    """Text config for the loop-recursion variant of Qwen4-Exp.

    ``layer_types`` holds one entry per *virtual* execution slot. All other
    fields (QSA indexer, PLE, hyper-connections, MoE, ...) are inherited
    unchanged from :class:`Qwen4ExpTextConfig`.
    """

    model_type = "qwen4_exp_text_loop"

    loop_prelude: int = 10
    loop_block_len: int = 20
    loop_repeats: int = 2
    loop_residual_scaling: bool = False

    def __post_init__(self, **kwargs):
        # Fills `layer_types` per physical layer when it is None.
        super().__post_init__(**kwargs)
        # Expand to one entry per virtual layer. The stock `__post_init__`
        # always yields exactly `num_hidden_layers` entries; a serialized
        # config is already expanded, hence the guard against double expansion.
        # Invalid loop parameters are left un-expanded on purpose: the
        # `@strict` class validators run after `__post_init__` and must be the
        # ones to report the error.
        if (
            len(self.layer_types) == self.num_hidden_layers
            and self._loop_params_valid()
        ):
            base = list(self.layer_types)
            self.layer_types = [base[i] for i in self.loop_plan]

    def _loop_params_valid(self) -> bool:
        num_layers = int(self.num_hidden_layers or 0)
        return (
            self.loop_repeats >= 1
            and self.loop_prelude >= 0
            and self.loop_block_len >= 1
            and self.loop_prelude + self.loop_block_len <= num_layers
        )

    @property
    def loop_plan(self) -> list[int]:
        """Physical layer index executed at each virtual position."""
        num_layers = int(self.num_hidden_layers or 0)
        prelude, block = self.loop_prelude, self.loop_block_len
        return (
            list(range(prelude))
            + list(range(prelude, prelude + block)) * self.loop_repeats
            + list(range(prelude + block, num_layers))
        )

    def validate_layer_type(self):
        """Accept both physical and virtual `layer_types` lengths.

        The stock validator requires ``len(layer_types) == num_hidden_layers``;
        this config intentionally expands ``layer_types`` to one entry per
        virtual layer, so either length is accepted. All other checks (allowed
        type names, legacy remapping) match the stock implementation.
        """
        layer_types = getattr(self, "layer_types", None)
        if layer_types is None or not hasattr(self, "num_hidden_layers"):
            return
        if (remapped := remap_legacy_layer_types(list(layer_types))) != list(
            layer_types
        ):
            self.layer_types = remapped
            layer_types = remapped
        if not all(
            layer_type in ALLOWED_ATTN_LAYER_TYPES for layer_type in layer_types
        ):
            raise ValueError(
                f"The `layer_types` entries must be in {ALLOWED_ATTN_LAYER_TYPES} "
                f"but got {layer_types}"
            )
        if self.num_hidden_layers is not None and len(layer_types) not in (
            self.num_hidden_layers,
            len(self.loop_plan),
        ):
            raise ValueError(
                f"`num_hidden_layers` ({self.num_hidden_layers}) must be equal to "
                f"the number of `layer_types` ({len(layer_types)}) or to the number "
                f"of virtual loop layers ({len(self.loop_plan)})"
            )

    def validate_loop_plan(self):
        """Class validator (run by `@strict` right after initialization)."""
        if self.loop_repeats < 1:
            raise ValueError(f"`loop_repeats` must be >= 1, got {self.loop_repeats}")
        if self.loop_prelude < 0:
            raise ValueError(f"`loop_prelude` must be >= 0, got {self.loop_prelude}")
        if self.loop_block_len < 1:
            raise ValueError(
                f"`loop_block_len` must be >= 1, got {self.loop_block_len}"
            )
        if self.loop_prelude + self.loop_block_len > self.num_hidden_layers:
            raise ValueError(
                f"`loop_prelude + loop_block_len` "
                f"({self.loop_prelude + self.loop_block_len}) must not exceed "
                f"`num_hidden_layers` ({self.num_hidden_layers})"
            )
        # PLE owns per-layer state; a PLE layer inside the repeated span would
        # execute several times against a single module. Reject it.
        loop_span = range(
            self.loop_prelude,
            self.loop_prelude + self.loop_block_len * self.loop_repeats,
        )
        conflicting = [
            layer_id
            for layer_id in (self.ple_layer_ids or [])
            if layer_id - 1 in loop_span
        ]
        if conflicting:
            raise ValueError(
                f"`ple_layer_ids` must not point inside the loop span "
                f"{loop_span.start}..{loop_span.stop - 1}, got {conflicting}"
            )


@strict
class Qwen4ExpLoopConfig(Qwen4ExpConfig):
    """Composite (vision + text) config for loop checkpoints."""

    model_type = "qwen4_exp_loop"
    sub_configs_defaults = {
        **Qwen4ExpConfig.sub_configs_defaults,
        "text_config": SubConfigSpec(config_class=Qwen4ExpLoopTextConfig),
    }


__all__ = ["Qwen4ExpLoopConfig", "Qwen4ExpLoopTextConfig"]
