# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Minimal vLLM worker extension for non-refit runtime utilities.

Weight transfer and reloading are handled natively by vLLM's
``WeightTransferEngine`` (``init_weight_transfer_engine``,
``start_weight_update``, ``start_draft_weight_update``, ``update_weights``,
``finish_weight_update``) and direct reload.
"""

from __future__ import annotations

import logging
import os
import socket
from pathlib import Path

import torch
from safetensors import safe_open
from vllm.distributed.parallel_state import get_pp_group

logger = logging.getLogger(__name__)


def _read_mtp_layer_weights_from_checkpoint(
    model_path: str, mtp_layer_indices: set[int]
) -> list[tuple[str, torch.Tensor]]:
    """Read only MTP layer tensors from a local HF safetensors checkpoint."""
    ckpt_dir = Path(model_path)
    prefixes = tuple(f"model.layers.{idx}." for idx in mtp_layer_indices)
    weights: list[tuple[str, torch.Tensor]] = []
    for path in sorted(ckpt_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118
                if key.startswith(prefixes):
                    weights.append((key, f.get_tensor(key)))
    return weights


class VllmInternalWorkerExtension:
    """Thin vLLM worker extension retaining only non-refit utilities."""

    def bind_numa(self) -> bool:
        """Pin this TP worker to its GPU's NUMA-local CPUs/memory."""
        from nemo_rl.distributed.numa_utils import (
            bind_to_gpu_numa,
            resolve_visible_gpu_id,
        )

        gpu_id = resolve_visible_gpu_id(torch.cuda.current_device())
        if gpu_id is None:
            return False
        return bind_to_gpu_numa(gpu_id)

    def report_device_id(self) -> str:
        """Retrieve the UUID of the current CUDA device."""
        from nemo_rl.utils.nvml import get_device_uuid

        return get_device_uuid(self.device.index)

    def report_node_hostname(self) -> str:
        """Return the host shared by worker processes on this node."""
        return socket.gethostname()

    def load_mtp_weights_from_disk(self, model_path: str) -> bool:
        """Load MTP draft weights from disk using vLLM's native reload lifecycle."""
        draft_model = getattr(
            getattr(self.model_runner, "drafter", None), "model", None
        )
        if draft_model is None:
            if get_pp_group().is_last_rank:
                raise RuntimeError(
                    "[mtp] vLLM speculative_config is set for MTP but the drafter "
                    "model is unavailable; cannot load MTP weights from disk."
                )
            return False

        predictor = draft_model.model
        mtp_layer_indices = set(
            range(
                predictor.mtp_start_layer_idx,
                predictor.mtp_start_layer_idx + predictor.num_mtp_layers,
            )
        )
        weights = _read_mtp_layer_weights_from_checkpoint(model_path, mtp_layer_indices)
        if not weights:
            raise ValueError(
                f"No MTP layer weights for layers {sorted(mtp_layer_indices)} "
                f"found in checkpoint at {model_path}."
            )

        draft_model_config = (
            self.model_runner.vllm_config.speculative_config.draft_model_config
        )
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.model_loader.reload import finish_reload, start_reload

        with set_current_vllm_config(self.model_runner.vllm_config):
            start_reload(draft_model)
            draft_model.load_weights(weights)
            finish_reload(draft_model, draft_model_config, self.device)
        logger.info(
            "[mtp] Loaded MTP draft weights for layers %s from %s",
            sorted(mtp_layer_indices),
            model_path,
        )
        return True

    def cleanup(self) -> None:
        """Cleanup hook kept for worker shutdown symmetry."""
        os.environ.pop("NEMO_RL_VLLM_WTE_ACTIVE", None)

    def start_gpu_profiling(self) -> None:
        """Start GPU profiling."""
        torch.cuda.profiler.start()

    def stop_gpu_profiling(self) -> None:
        """Stop GPU profiling."""
        torch.cuda.profiler.stop()
