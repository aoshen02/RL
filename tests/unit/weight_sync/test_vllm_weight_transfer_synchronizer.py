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

from __future__ import annotations

from typing import Any

import pytest

from nemo_rl.weight_sync.factory import create_weight_synchronizer
from nemo_rl.weight_sync.vllm_weight_transfer_synchronizer import (
    VllmWeightTransferSynchronizer,
    resolve_vllm_weight_transfer_backend,
)


class _DummyCluster:
    def get_master_address_and_port(self) -> tuple[str, int]:
        return ("10.0.0.1", 29500)


class _DummyGeneration:
    def __init__(self, cfg: dict[str, Any], total_workers: int = 4) -> None:
        self.cfg = cfg
        self._total_workers = total_workers
        self.events: list[tuple[str, Any]] = []

    def total_wte_workers(self) -> int:
        return self._total_workers

    def prepare_for_generation(self, tags: list[str] | None = None) -> None:
        self.events.append(("prepare_for_generation", tags))

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        self.events.append(("init_wte", init_info))

    def start_weight_update(self, weight_version: str | None = None) -> None:
        self.events.append(("start_wu", weight_version))

    def start_draft_weight_update(self, weight_version: str | None = None) -> None:
        self.events.append(("start_draft_wu", weight_version))

    def update_weights(self, update_info: Any) -> None:
        self.events.append(("update_weights", update_info))

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self.events.append(("finish_wu", weight_version))

    def shutdown_weight_transfer_engine(self) -> None:
        self.events.append(("shutdown_wte", None))


class _DummyPolicy:
    def __init__(self) -> None:
        self.cfg = {"offload_policy_before_refit": False}
        self.events: list[tuple[str, Any]] = []

    def offload_before_refit(self) -> None:
        self.events.append(("offload_before_refit", None))

    def offload_after_refit(self) -> None:
        self.events.append(("offload_after_refit", None))

    def sync_weights_via_vllm_wte(
        self,
        *,
        backend: str,
        client: Any,
        weight_version: str,
        kv_scales: Any = None,
        refit_timeout_s: float | None = None,
    ) -> None:
        del kv_scales, refit_timeout_s
        self.events.append(("sync_wte", (backend, weight_version)))
        client.start_weight_update(weight_version=weight_version)
        client.update_weights({"chunk": 0})
        client.finish_weight_update(weight_version=weight_version)


@pytest.mark.parametrize(
    ("cfg", "colocated", "expected"),
    [
        ({}, True, "ipc"),
        ({}, False, "nccl"),
        ({"refit_transport": "nccl_reshard"}, False, "nccl_m2n"),
        ({"refit_transport": "nixl"}, False, "sharded_nixl"),
        ({"refit_transport": "modelexpress"}, False, "modelexpress"),
        ({"refit_transport": "vllm_s3_sparse"}, False, "sparse_disk"),
        ({"refit_transport": "vllm_zmq_sparse"}, False, "sparse_nccl"),
        ({"vllm_kwargs": {"weight_transfer_config": {"backend": "connex"}}}, False, "connex"),
    ],
)
def test_resolve_vllm_weight_transfer_backend(
    cfg: dict[str, Any], colocated: bool, expected: str
) -> None:
    assert resolve_vllm_weight_transfer_backend(cfg, colocated=colocated) == expected


def test_factory_routes_vllm_to_native_wte_synchronizer() -> None:
    policy = _DummyPolicy()
    gen = _DummyGeneration(cfg={}, total_workers=4)
    sync = create_weight_synchronizer(
        policy=policy,
        generation=gen,
        generation_backend="vllm",
        colocated=False,
        train_cluster=_DummyCluster(),
        inference_cluster=_DummyCluster(),
    )
    assert isinstance(sync, VllmWeightTransferSynchronizer)
    assert sync.backend == "nccl"
    assert sync.is_stale

    sync.init_communicator()
    sync.sync_weights()
    assert not sync.is_stale
    assert gen.events == [
        (
            "init_wte",
            {
                "backend": "nccl",
                "packed": True,
                "master_address": "10.0.0.1",
                "master_port": 29500,
                "rank_offset": 1,
                "world_size": 5,
            },
        ),
        ("start_wu", "v1"),
        ("update_weights", {"chunk": 0}),
        ("finish_wu", "v1"),
    ]
    assert policy.events == [("sync_wte", ("nccl", "v1"))]

    sync.shutdown()
    assert gen.events[-1] == ("shutdown_wte", None)


def test_colocated_ipc_lifecycle_and_reconcile() -> None:
    policy = _DummyPolicy()
    gen = _DummyGeneration(cfg={}, total_workers=2)
    sync = create_weight_synchronizer(
        policy=policy,
        generation=gen,
        generation_backend="vllm",
        colocated=True,
    )
    assert isinstance(sync, VllmWeightTransferSynchronizer)
    assert sync.backend == "ipc"

    sync.sync_weights()
    assert policy.events == [
        ("offload_before_refit", None),
        ("sync_wte", ("ipc", "v1")),
        ("offload_after_refit", None),
    ]
    assert gen.events == [
        ("init_wte", {"backend": "ipc", "packed": True}),
        ("prepare_for_generation", ["weights"]),
        ("start_wu", "v1"),
        ("update_weights", {"chunk": 0}),
        ("finish_wu", "v1"),
        ("prepare_for_generation", ["kv_cache"]),
    ]
    assert sync.reconcile_communicator(absent_shards=[1]) is True
    assert sync.reconcile_communicator(absent_shards=[]) is False


def test_vllm_backend_has_no_layerwise_or_custom_refit_machinery() -> None:
    import inspect

    from nemo_rl.models.generation.vllm import vllm_backend

    src = inspect.getsource(vllm_backend)
    for forbidden in (
        "reload.layerwise",
        "initialize_layerwise_reload",
        "deepseek_v4_fp8",
        "packed_broadcast_consumer",
        "update_weights_via_ipc_zmq",
        "refit_with_reload_api",
    ):
        assert forbidden not in src
    ext = vllm_backend.VllmInternalWorkerExtension
    for kept in ("bind_numa", "report_device_id", "report_node_hostname", "cleanup"):
        assert hasattr(ext, kept)
