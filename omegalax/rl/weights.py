"""Policy weights in one process: trainer copy on a device sub-mesh, engine replicas, sync."""

from __future__ import annotations

import time
from typing import Sequence

import jax
import numpy as np
from flax import nnx
from jax.sharding import NamedSharding

from omegalax.distributed.mesh import mesh_rules
from omegalax.engine import Engine
from omegalax.engine.engine import _inference_layout, _put
from omegalax.models.qwen3.loader import create_qwen3_from_safetensors
from omegalax.models.qwen3_5.loader import create_qwen3_5_from_safetensors
from omegalax.models.qwen3_5.model import Qwen3_5ForCausalLM
from omegalax.models.sharding_runtime import _finalize_q_shardings
from omegalax.models.qwen3.model import Qwen3
from omegalax.text import api as text_api

_AXES = ("tp", "fsdp", "dp")


def sub_mesh(devices: Sequence[jax.Device], tp: int, fsdp: int, dp: int) -> jax.sharding.Mesh:
    if tp * fsdp * dp != len(devices):
        raise ValueError(f"Mesh ({tp}, {fsdp}, {dp}) does not match {len(devices)} devices.")
    return jax.make_mesh((tp, fsdp, dp), _AXES, devices=list(devices))


def _model_class(cfg):
    return Qwen3_5ForCausalLM if isinstance(cfg, text_api.Qwen3_5TextConfig) else Qwen3


def load_causal_lm(path: str, mesh: jax.sharding.Mesh) -> tuple[nnx.Module, object]:
    """Text-only causal LM from a HF safetensors directory, sharded on ``mesh``."""
    cfg = text_api.align_config_to_mesh(text_api.resolve_config(path), mesh)
    sizes = {a: int(mesh.shape[a]) for a in _AXES}
    with jax.set_mesh(mesh):
        if isinstance(cfg, text_api.Qwen3_5TextConfig):
            vlm, _ = create_qwen3_5_from_safetensors(
                path, tp_size=sizes["tp"], fsdp_size=sizes["fsdp"], dp_size=sizes["dp"]
            )
            with mesh_rules(mesh):
                abstract = nnx.eval_shape(lambda: Qwen3_5ForCausalLM(cfg, rngs=nnx.Rngs(0)))
            state = nnx.state(abstract)
            vlm_state = nnx.to_pure_dict(nnx.state(vlm))
            nnx.replace_by_pure_dict(state, {k: v for k, v in vlm_state.items() if k != "vision"})
            model = nnx.merge(nnx.graphdef(abstract), state)
            _finalize_q_shardings(model, mesh)
        else:
            model = create_qwen3_from_safetensors(
                path, tp_size=sizes["tp"], fsdp_size=sizes["fsdp"], dp_size=sizes["dp"]
            )
    return model, cfg


def engine_replica(params: dict, cfg, mesh: jax.sharding.Mesh) -> nnx.Module:
    """``params`` (the trainer's pure dict, FSDP-sharded on its own devices) as a model on
    ``mesh`` in the engine's inference dtypes, built device to device piece by piece like a
    weight push (``Engine.update_weights``)."""
    cfg = text_api.align_config_to_mesh(cfg, mesh)
    with mesh_rules(mesh):
        abstract = nnx.eval_shape(lambda: _model_class(cfg)(cfg, rngs=nnx.Rngs(0)))
        specs = jax.tree.leaves(nnx.get_partition_spec(nnx.state(abstract)))
    state = jax.tree.map(lambda x: x, nnx.state(abstract))
    nnx.replace_by_pure_dict(state, params)
    layout = _inference_layout(abstract, state, int(mesh.shape["tp"]))
    leaves = [
        jax.block_until_ready(_put(x, NamedSharding(mesh, spec), dtype))
        for x, spec, (dtype, _, _) in zip(jax.tree.leaves(state), specs, layout)
    ]
    model = nnx.merge(nnx.graphdef(abstract), jax.tree.unflatten(jax.tree.structure(state), leaves))
    _finalize_q_shardings(model, mesh)
    return model


class WeightSync:
    """Trainer params -> engines with no copy of the model on the trainer devices. Each engine
    assembles its shards from the trainer's FSDP shards: every piece is cast to the engine's
    inference dtype on the trainer device that holds it and copied device to device
    (``Engine.update_weights``); the engines' threads do this at once, one leaf at a time each.
    Engines built by ``engine_replica`` hold the inference dtypes, so their own cast is the
    identity (they still regroup DeltaNet qkv channels per TP shard on every update)."""

    def __init__(self, graphdef: nnx.GraphDef, params: nnx.State):
        model = nnx.merge(graphdef, params)
        layout = _inference_layout(model, nnx.state(model), 1)
        self.mesh = jax.tree.leaves(params)[0].sharding.mesh
        self._dtypes = [d for d, _, _ in layout]
        self.engines: list[Engine] = []

    def add(self, engine: Engine) -> None:
        self.engines.append(engine)

    def push(self, params: nnx.State, version: int) -> dict[str, float]:
        t0 = time.perf_counter()
        pure = nnx.to_pure_dict(params)
        futures = [engine.update_weights(pure, version) for engine in self.engines]
        metrics = {}
        for i, f in enumerate(futures):
            for k, v in f.result().items():
                if k != "version":
                    metrics[f"sync/engine{i}/{k}"] = v
        metrics["sync/total_s"] = time.perf_counter() - t0
        return metrics

    def snapshot(self, params: nnx.State) -> dict:
        """The policy in inference dtypes in host memory, one leaf at a time."""
        pure = nnx.to_pure_dict(params)
        with jax.set_mesh(self.mesh):
            leaves = [np.asarray(x.astype(d)) for x, d in zip(jax.tree.leaves(pure), self._dtypes)]
        return jax.tree.unflatten(jax.tree.structure(pure), leaves)
