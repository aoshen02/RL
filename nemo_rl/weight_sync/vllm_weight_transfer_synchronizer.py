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

"""WeightSynchronizer driving vLLM's native WeightTransferEngine (WTE) APIs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any, Optional

from nemo_rl.utils.timer import Timer
from nemo_rl.weight_sync.interfaces import WeightSynchronizer

_REFIT_TRANSPORT_TO_VLLM_BACKEND: dict[str, str] = {
    "nccl_reshard": "nccl_m2n",
    "nixl": "sharded_nixl",
    "modelexpress": "modelexpress",
    "vllm_s3_sparse": "sparse_disk",
    "vllm_zmq_sparse": "sparse_nccl",
}


def resolve_vllm_weight_transfer_backend(
    generation_cfg: Mapping[str, Any],
    *,
    colocated: bool,
) -> str:
    """Map NeMo-RL generation config + colocation mode to a vLLM native WTE backend."""
    vllm_kwargs = generation_cfg.get("vllm_kwargs") or {}
    wtc = vllm_kwargs.get("weight_transfer_config")
    if isinstance(wtc, Mapping) and wtc.get("backend"):
        return str(wtc["backend"])

    refit_transport = generation_cfg.get("refit_transport")
    if refit_transport:
        backend = _REFIT_TRANSPORT_TO_VLLM_BACKEND.get(str(refit_transport))
        if backend is None:
            raise ValueError(
                f"Unsupported vLLM refit_transport={refit_transport!r}; "
                f"supported: {sorted(_REFIT_TRANSPORT_TO_VLLM_BACKEND)}"
            )
        return backend
    return "ipc" if colocated else "nccl"


class NeMoRayVLLMWeightSyncClient:
    """Structural vLLM ``VLLMWeightSyncClient`` fanning out across NeMo-RL vLLM workers."""

    def __init__(self, generation: Any) -> None:
        self._generation = generation
        self._paused = False

    @property
    def total_workers(self) -> int:
        return int(self._generation.total_wte_workers())

    def is_paused(self) -> bool:
        return self._paused

    def pause_generation(self, **_kwargs: Any) -> None:
        if hasattr(self._generation, "pause_generation_for_refit"):
            self._generation.pause_generation_for_refit()
        self._paused = True

    def resume_generation(self) -> None:
        if hasattr(self._generation, "resume_generation_after_refit"):
            self._generation.resume_generation_after_refit()
        self._paused = False

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        self._generation.init_weight_transfer_engine(init_info)

    def start_weight_update(self, weight_version: str | None = None) -> None:
        self._generation.start_weight_update(weight_version=weight_version)

    def start_draft_weight_update(self, weight_version: str | None = None) -> None:
        self._generation.start_draft_weight_update(weight_version=weight_version)

    def update_weights(
        self, update_info: dict[str, Any] | list[dict[str, Any]]
    ) -> None:
        self._generation.update_weights(update_info)

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self._generation.finish_weight_update(weight_version=weight_version)

    def update_kv_cache_scales(self, kv_scales: dict[str, float]) -> None:
        if kv_scales and hasattr(self._generation, "update_kv_cache_scales"):
            self._generation.update_kv_cache_scales(kv_scales)

    def shutdown_weight_transfer_engine(self) -> None:
        self._generation.shutdown_weight_transfer_engine()


class VllmWeightTransferSynchronizer(WeightSynchronizer):
    """Unified weight synchronizer for vLLM via native ``WeightTransferEngine``.

    Replaces NeMo-RL's custom vLLM IPC+ZMQ, StatelessProcessGroup NCCL,
    ``nccl_reshard``, NIXL, sparse-delta, and manual ``reload.layerwise`` paths
    with vLLM's native ``init_weight_transfer_engine`` / ``start_weight_update``
    / ``update_weights`` / ``finish_weight_update`` lifecycle and direct reload.
    """

    def __init__(
        self,
        *,
        policy: Any,
        generation: Any,
        colocated: bool,
        train_cluster: Optional[Any] = None,
        inference_cluster: Optional[Any] = None,
        refit_buffer_size_gb: Optional[float | int] = None,
        refit_timeout_s: Optional[float] = None,
        offload_policy_before_refit: bool = False,
    ) -> None:
        self._policy = policy
        self._generation = generation
        self._colocated = colocated
        self._train_cluster = train_cluster
        self._inference_cluster = inference_cluster
        self._refit_buffer_size_gb = refit_buffer_size_gb
        self._refit_timeout_s = refit_timeout_s
        self._offload_policy_before_refit = offload_policy_before_refit
        self._backend = resolve_vllm_weight_transfer_backend(
            generation.cfg, colocated=colocated
        )
        self._client = NeMoRayVLLMWeightSyncClient(generation)
        self._initialized = False
        self._stale = True
        self._weight_version = 0

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_stale(self) -> bool:
        return self._stale

    def _build_init_info(self) -> dict[str, Any]:
        init_info: dict[str, Any] = {"backend": self._backend, "packed": True}
        if self._refit_buffer_size_gb is not None:
            init_info["packed_buffer_size_bytes"] = int(
                float(self._refit_buffer_size_gb) * (1024**3)
            )
        else:
            # Default to 4 GiB packed buffers for high-VRAM NVL72/Hopper links.
            init_info["packed_buffer_size_bytes"] = 4 * (1024**3)
        if self._backend in ("nccl", "sparse_nccl"):
            init_info["use_load_plan"] = True
        if self._backend in ("sharded_nixl", "sharded_rdt"):
            init_info["num_consumers"] = self._client.total_workers
        if self._backend in ("nccl", "sparse_nccl", "nccl_m2n"):
            if self._train_cluster is None:
                raise ValueError(
                    f"train_cluster is required for vLLM WTE backend={self._backend!r}"
                )
            master_address, master_port = (
                self._train_cluster.get_master_address_and_port()
            )
            init_info.update(
                master_address=master_address,
                master_port=master_port,
                rank_offset=1,
                world_size=1 + self._client.total_workers,
            )
        return init_info

    def init_communicator(self) -> None:
        if self._initialized:
            return
        init_info = self._build_init_info()
        if hasattr(self._policy, "init_vllm_weight_transfer"):
            self._policy.init_vllm_weight_transfer(
                init_info=init_info, client=self._client
            )
        else:
            self._client.init_weight_transfer_engine(init_info)
        self._initialized = True

    def sync_weights(
        self,
        *,
        timer: Optional[Timer] = None,
        kv_scales: Optional[dict[str, float]] = None,
    ) -> Optional[dict[str, float]]:
        if not self._initialized:
            self.init_communicator()

        if self._colocated or self._offload_policy_before_refit:
            self._policy.offload_before_refit()
        if self._colocated:
            self._generation.prepare_for_generation(tags=["weights"])

        self._weight_version += 1
        version_str = f"v{self._weight_version}"
        sync_succeeded = False
        try:
            timer_ctx = (
                timer.time("prepare_for_generation/transfer_and_update_weights")
                if timer is not None
                else nullcontext()
            )
            with timer_ctx:
                futures = self._policy.sync_weights_via_vllm_wte(
                    backend=self._backend,
                    client=self._client,
                    weight_version=version_str,
                    kv_scales=kv_scales,
                    refit_timeout_s=self._refit_timeout_s,
                )
                if futures is not None:
                    import ray

                    ray.get(futures)
            sync_succeeded = True
        finally:
            if self._colocated:
                self._policy.offload_after_refit()
                self._generation.prepare_for_generation(tags=["kv_cache"])

        self._stale = not sync_succeeded
        return None

    def reconcile_communicator(
        self, absent_shards: Sequence[int], force: bool = False
    ) -> Optional[bool]:
        if not force and not absent_shards:
            return False if self._initialized else None
        self.shutdown()
        self.init_communicator()
        return True

    def shutdown(self) -> None:
        if not self._initialized:
            return
        try:
            if hasattr(self._policy, "shutdown_vllm_weight_transfer"):
                self._policy.shutdown_vllm_weight_transfer()
        finally:
            self._client.shutdown_weight_transfer_engine()
            self._initialized = False
