# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp model package."""

from typing import TYPE_CHECKING, Any

from .common.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionBase,
    HyperConnectionConfig,
)

if TYPE_CHECKING:
    from .nvidia.model import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )
    from .nvidia.model_loop import (
        Qwen4ExpLoopForCausalLM,
        Qwen4ExpLoopForConditionalGeneration,
    )
    from .nvidia.mtp import Qwen4ExpMTP


def __getattr__(name: str) -> Any:
    if name in {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpLoopForCausalLM",
        "Qwen4ExpLoopForConditionalGeneration",
        "Qwen4ExpMTP",
    }:
        from vllm.platforms import current_platform

        if current_platform.is_xpu() or current_platform.is_tpu():
            raise NotImplementedError("Qwen4Exp currently supports CUDA and ROCm only")
        if name.startswith("Qwen4ExpLoop"):
            if current_platform.is_rocm():
                raise NotImplementedError(
                    "Qwen4Exp loop models currently support CUDA only"
                )
            from .nvidia.model_loop import (
                Qwen4ExpLoopForCausalLM,
                Qwen4ExpLoopForConditionalGeneration,
            )

            return {
                "Qwen4ExpLoopForCausalLM": Qwen4ExpLoopForCausalLM,
                "Qwen4ExpLoopForConditionalGeneration": (
                    Qwen4ExpLoopForConditionalGeneration
                ),
            }[name]
        if current_platform.is_rocm():
            from .amd.model import (
                Qwen4ExpForCausalLM,
                Qwen4ExpForConditionalGeneration,
            )
            from .amd.mtp import Qwen4ExpMTP
        else:
            from .nvidia.model import (
                Qwen4ExpForCausalLM,
                Qwen4ExpForConditionalGeneration,
            )
            from .nvidia.mtp import Qwen4ExpMTP

        return {
            "Qwen4ExpForCausalLM": Qwen4ExpForCausalLM,
            "Qwen4ExpForConditionalGeneration": (Qwen4ExpForConditionalGeneration),
            "Qwen4ExpMTP": Qwen4ExpMTP,
        }[name]
    raise AttributeError(name)


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionBase",
    "HyperConnectionConfig",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpLoopForCausalLM",
    "Qwen4ExpLoopForConditionalGeneration",
    "Qwen4ExpMTP",
]
