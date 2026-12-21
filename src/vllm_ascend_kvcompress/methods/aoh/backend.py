# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...host.contracts import allowed_scheduler_block_sizes
from ..backend import CompressionBackend
from ..base import MethodRuntimeSpec, ModelShape
from .config import AoHConfig


class AoHBackend(CompressionBackend):
    name = "aoh"

    def __init__(
        self, options: Mapping[str, Any], vllm_config: Any, model_shape: ModelShape
    ):
        super().__init__(vllm_config, model_shape)
        self.config = AoHConfig.parse(options)
        model = vllm_config.model_config
        self.limit = int(model.max_model_len)
        self.size = int(vllm_config.parallel_config.tensor_parallel_size)
        if self.size < 1 or model_shape.num_kv_heads % self.size:
            raise ValueError("AoH requires TP size to divide KV heads")
        if model_shape.model_type not in {"qwen3_5_text", "qwen3_5_moe_text"}:
            raise ValueError("AoH requires a Qwen3.5 text model")
        group = model_shape.num_attention_heads // model_shape.num_kv_heads
        ratio = self.config.window.ratio
        supported = (
            group in (1, 2, 4, 8, 16)
            and model_shape.head_dim in (64, 128, 256)
            and self.limit * ratio.numerator + ratio.denominator < 2**31
            and self.config.window.minimum < 2**30
        )
        self.fast = supported and self.config.implementation != "reference"
        if self.config.implementation == "triton" and not supported:
            raise ValueError("AoH shape or ratio unsupported by Triton")
        self.graph = not model.enforce_eager
        if self.graph:
            compilation = getattr(vllm_config, "compilation_config", None)
            mode = getattr(compilation, "cudagraph_mode", None)
            if not self.fast or getattr(mode, "name", None) not in {
                "FULL_AND_PIECEWISE",
                "FULL_DECODE_ONLY",
                "PIECEWISE",
                "NONE",
            }:
                raise ValueError(
                    "AoH needs eager or decode-only FULL / PIECEWISE graphs"
                )
        self.swaps = ()
        if (
            self.config.balance_tp
            and self.size > 1
            and (
                self.size != 2
                or model_shape.num_kv_heads != 2
                or getattr(vllm_config, "lora_config", None) is not None
                or getattr(vllm_config, "quant_config", None) is not None
                or getattr(model, "quantization", None) is not None
            )
        ):
            raise ValueError(
                "AoH balancing requires dense TP2 with two KV heads and no LoRA"
            )
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("AoH requires --no-enable-prefix-caching")
        if vllm_config.speculative_config is not None:
            raise ValueError("AoH does not support speculative decoding")
        # No post-sampling transactions. Advertise the aligned upper bound
        # for the shared cache validator, outside the reachable trigger range.
        alignment = math.lcm(*allowed_scheduler_block_sizes(vllm_config))
        bound = ((self.limit + alignment - 1) // alignment) * alignment
        self.runtime_spec = MethodRuntimeSpec(bound + 1, 1, bound)
        self.labels = None

    def table(self, verify_weights=False):
        from .classification import load_table

        labels = load_table(
            self.config.table_dir,
            Path(self.vllm_config.model_config.model),
            self.model_shape,
            verify_weights=verify_weights,
        )

        if self.config.balance_tp and self.size == 2:
            from .balance import balance

            labels, self.swaps = balance(labels)
        return labels

    def prepare_model_load(self, runner):
        self.labels = self.table(verify_weights=True)

    def create_method(self):
        from .runtime import AoHMethod

        if self.labels is None:
            raise RuntimeError("AoH classification was not prepared")
        return AoHMethod(self)

    def create_scheduler(self, scheduler):
        from .runtime import AoHScheduler

        return AoHScheduler(scheduler, self)

    def create_provider(self):
        from .runtime import AoHProvider

        return AoHProvider(self)
