# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native vLLM quantization_config builders for FP8, MXFP8, and NVFP4 rollouts.

Online quantization and post-load weight processing are delegated directly to
vLLM's native Direct Reload lifecycle (no custom EngineCore monkeypatching or
worker-side quantizer wrappers).
"""

from __future__ import annotations

import os
from typing import Any, get_args

from transformers import AutoConfig


def init_fp8(
    vllm_cfg: dict[str, Any], model_name: str, model_parallel_size: int
) -> dict[str, Any]:
    """Build native vLLM engine kwargs for FP8 / MXFP8 online quantization."""
    del model_parallel_size
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    kv_cache_dtype = vllm_cfg["kv_cache_dtype"]
    if kv_cache_dtype == "fp8_per_token_head":
        from vllm.config.cache import CacheDType

        if kv_cache_dtype not in get_args(CacheDType):
            raise ValueError(
                "fp8_per_token_head requires vLLM with fp8_per_token_head support"
            )
    if (
        getattr(config, "model_type", None) == "deepseek_v4"
        and kv_cache_dtype.startswith("fp8")
        and kv_cache_dtype != "fp8_ds_mla"
    ):
        raise ValueError(
            "DeepSeek V4 requires kv_cache_dtype='fp8_ds_mla' when using an "
            f"FP8 KV cache, but got {kv_cache_dtype!r}."
        )

    is_mx = bool(vllm_cfg.get("is_mx"))
    if vllm_cfg.get("use_deep_gemm", False) and not is_mx:
        os.environ["VLLM_USE_DEEP_GEMM"] = "1"
        os.environ.setdefault("VLLM_USE_DEEP_GEMM_E8M0", "0")

    ignore = [
        p.strip()
        for p in (vllm_cfg.get("quantization_ignore_patterns") or [])
        if p and p.strip()
    ]
    if is_mx:
        quant_cfg: dict[str, Any] = {
            "quant_method": "mxfp8",
            "ignored_layers": ignore,
        }
    else:
        quant_cfg = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "ignored_layers": ignore,
        }
    return {"hf_overrides": {"quantization_config": quant_cfg}}


def build_nvfp4_pertoken_hf_quant_config(ignore: list[str]) -> dict[str, Any]:
    """Build native vLLM ModelOpt NVFP4 HF quantization_config override."""
    return {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "producer": {"name": "modelopt"},
        "ignore": list(ignore),
        "config_groups": {
            "group_0": {
                "weights": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "input_activations": {
                    "dynamic": True,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "targets": ["Linear"],
            }
        },
    }


def configure_nvfp4_pertoken_engine_kwargs(
    llm_kwargs: dict[str, Any],
    ignore: list[str],
    *,
    explicit_engine_kwargs: dict[str, Any] | None = None,
) -> None:
    """Configure vLLM engine kwargs for native NVFP4 online weight reload."""
    del explicit_engine_kwargs
    llm_kwargs["quantization"] = "modelopt_fp4"
    llm_kwargs["load_format"] = "dummy"
    hf_overrides = llm_kwargs.setdefault("hf_overrides", {})
    hf_overrides["quantization_config"] = build_nvfp4_pertoken_hf_quant_config(ignore)
