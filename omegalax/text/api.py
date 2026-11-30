"""Architecture-specific API for text-only causal language models."""

from __future__ import annotations

import dataclasses
import os

import jax
import jax.numpy as jnp
from flax import nnx
from jax.sharding import Mesh, PartitionSpec

from omegalax.distributed.mesh import ensure_mesh
from omegalax.models.shard_config import axis_rules_for_mesh, shard_config_for_mesh
from omegalax.models.sharding_runtime import (
    batch_partition_spec as runtime_batch_partition_spec,
    init_model_sharded,
    shard_batch as runtime_shard_batch,
    shard_batch_dict as runtime_shard_batch_dict,
)
from omegalax.models.qwen3 import registry as qwen3_registry
from omegalax.models.qwen3.model import Qwen3
from omegalax.models.qwen3_5 import Qwen3_5TextConfig
from omegalax.models.qwen3_5.config import (
    is_supported_qwen3_5_model_id,
    list_supported_qwen3_5_model_ids,
    make_config as make_qwen3_5_config,
    make_config_from_hf as make_qwen3_5_config_from_hf,
)
from omegalax.models.qwen3_5.model import Qwen3_5ForCausalLM
from omegalax.models.params_utils import load_hf_config_from_source

ModelConfig = qwen3_registry.Qwen3Config
TextConfig = ModelConfig | Qwen3_5TextConfig
registry = qwen3_registry

list_qwen3_dense_model_ids = qwen3_registry.list_qwen3_dense_model_ids
list_qwen3_moe_model_ids = qwen3_registry.list_qwen3_moe_model_ids


def resolve_config(model_or_id: str | TextConfig) -> TextConfig:
    """Resolve text config from model id (Qwen3 or Qwen3.5) or pass through."""
    if not isinstance(model_or_id, str):
        return model_or_id

    if qwen3_registry.is_supported_model_id(model_or_id):
        return qwen3_registry.build_config(model_or_id)
    if is_supported_qwen3_5_model_id(model_or_id):
        return make_qwen3_5_config(model_or_id).text_config

    hf_cfg = load_hf_config_from_source(model_or_id)
    model_type = hf_cfg.get("model_type")
    if model_type in {"qwen3", "qwen3_moe"}:
        return qwen3_registry.make_config_from_hf(hf_cfg)
    if model_type in {"qwen3_5", "qwen3_5_moe"}:
        return make_qwen3_5_config_from_hf(hf_cfg).text_config

    raise ValueError(
        f"Unsupported text model/config source '{model_or_id}'. "
        f"Supported Qwen3 ids: {sorted(set(qwen3_registry.list_qwen3_dense_model_ids() + qwen3_registry.list_qwen3_moe_model_ids()))}; "
        f"supported Qwen3.5 ids: {list_supported_qwen3_5_model_ids()}."
    )


def align_config_to_mesh(cfg: TextConfig, mesh: Mesh) -> TextConfig:
    """Drop singleton mesh axes from sharding specs to avoid degenerate constraints."""
    if isinstance(cfg, (qwen3_registry.Qwen3Config, Qwen3_5TextConfig)):
        return dataclasses.replace(cfg, shd_cfg=shard_config_for_mesh(cfg.shd_cfg, mesh))
    raise TypeError(f"Unsupported text config type: {type(cfg)}")


def batch_partition_spec(cfg: TextConfig) -> PartitionSpec:
    """Return the token batch partition spec for a text config."""
    if isinstance(cfg, (qwen3_registry.Qwen3Config, Qwen3_5TextConfig)):
        return runtime_batch_partition_spec(cfg.shd_cfg)
    raise TypeError(f"Unsupported text config type: {type(cfg)}")


def shard_batch(token_ids_BT: jax.Array, cfg: TextConfig, mesh: Mesh) -> jax.Array:
    """Shard a token batch for model families that implement input sharding."""
    if isinstance(cfg, (qwen3_registry.Qwen3Config, Qwen3_5TextConfig)):
        return runtime_shard_batch(token_ids_BT, cfg.shd_cfg, mesh)
    raise TypeError(f"Unsupported text config type: {type(cfg)}")


def shard_batch_dict(batch: dict, cfg: TextConfig, mesh: Mesh) -> dict[str, jax.Array]:
    """Shard every array in a batch dict (batch dim sharded, rest replicated)."""
    if isinstance(cfg, (qwen3_registry.Qwen3Config, Qwen3_5TextConfig)):
        return runtime_shard_batch_dict(batch, cfg.shd_cfg, mesh)
    raise TypeError(f"Unsupported text config type: {type(cfg)}")


def init_model(
    model_or_id: str | TextConfig,
    rng: jax.Array,
    *,
    tp_size: int | None = None,
    fsdp_size: int | None = None,
    dp_size: int | None = None,
) -> tuple[nnx.Module, TextConfig]:
    """Initialize a text-only model (Qwen3 or Qwen3.5 text) and return (model, cfg)."""
    cfg = resolve_config(model_or_id)
    mesh = ensure_mesh(tp_size=tp_size, fsdp_size=fsdp_size, dp_size=dp_size)
    cfg = align_config_to_mesh(cfg, mesh)

    return init_model_sharded(model_class(cfg), cfg, rng, mesh, axis_rules_for_mesh(mesh)), cfg


def load_pretrained(
    model_id_or_path: str,
    *,
    tp_size: int | None = None,
    fsdp_size: int | None = None,
    dp_size: int | None = None,
) -> tuple[nnx.Module, TextConfig]:
    """Load a text-only model (Qwen3, or the text model of a Qwen3.5 checkpoint) from HuggingFace
    safetensors: a local directory or a Hub id. Without sizes, the active mesh is used."""
    from huggingface_hub import snapshot_download

    from omegalax.models.qwen3.loader import create_qwen3_from_safetensors
    from omegalax.models.qwen3_5 import create_qwen3_5_causal_lm_from_safetensors

    path = model_id_or_path if os.path.isdir(model_id_or_path) else snapshot_download(model_id_or_path)
    cfg = resolve_config(path)
    mesh = ensure_mesh(tp_size=tp_size, fsdp_size=fsdp_size, dp_size=dp_size)
    if isinstance(cfg, Qwen3_5TextConfig):
        with jax.set_mesh(mesh):
            return create_qwen3_5_causal_lm_from_safetensors(path)
    with jax.set_mesh(mesh):
        return create_qwen3_from_safetensors(path), align_config_to_mesh(cfg, mesh)


def model_class(cfg: TextConfig) -> type[nnx.Module]:
    if isinstance(cfg, qwen3_registry.Qwen3Config):
        return Qwen3
    if isinstance(cfg, Qwen3_5TextConfig):
        return Qwen3_5ForCausalLM
    raise ValueError(f"Unsupported text config type: {type(cfg)}")


def forward(model: nnx.Module, token_ids_BT: jax.Array, pad_id: int, cfg: TextConfig):
    """Forward pass returning hidden states before lm_head, plus aux loss."""
    segment_ids_BT = 1 * (token_ids_BT != pad_id)

    if isinstance(model, (Qwen3, Qwen3_5ForCausalLM)):
        return model(token_ids_BT, segment_ids_BT, None, jnp.array(0, dtype=jnp.int32))

    raise ValueError(f"Unsupported text model type: {type(model)}")
