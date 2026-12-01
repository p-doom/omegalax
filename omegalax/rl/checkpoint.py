"""Resumable RL state (the trainer's float32 params and optimizer state, and the loop's position) and policy
snapshots in inference dtypes."""

from __future__ import annotations

from pathlib import Path

import jax
import orbax.checkpoint as ocp
from flax import nnx

from omegalax.rl.trainer import Trainer
from omegalax.trainers import checkpoint_utils


def manager(directory: Path) -> ocp.CheckpointManager:
    registry = ocp.handlers.DefaultCheckpointHandlerRegistry()
    checkpoint_utils.register_train_state_handler(registry)
    registry.add("loop", ocp.args.JsonSave, ocp.handlers.JsonCheckpointHandler)
    registry.add("loop", ocp.args.JsonRestore, ocp.handlers.JsonCheckpointHandler)
    # Orbax deletes the previous step only once the new one is committed.
    options = ocp.CheckpointManagerOptions(max_to_keep=1, step_format_fixed_length=6)
    return ocp.CheckpointManager(Path(directory).resolve(), options=options, handler_registry=registry)


def save(mngr: ocp.CheckpointManager, trainer: Trainer, loop_state: dict) -> None:
    """Asynchronous after the device-to-host copy, so the next step may donate the saved buffers."""
    mngr.save(trainer.version, args=ocp.args.Composite(
        train_state=ocp.args.PyTreeSave({"master": trainer.params, "opt_state": trainer.opt_state}),
        loop=ocp.args.JsonSave(loop_state),
    ))


def restore(mngr: ocp.CheckpointManager, trainer: Trainer) -> dict:
    """Loads the latest step into ``trainer`` and returns the loop state saved with it."""
    step = mngr.latest_step()
    if step is None:
        raise FileNotFoundError(f"No checkpoint under {mngr.directory}.")
    abstract = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding),
        {"master": trainer.params, "opt_state": trainer.opt_state},
    )
    restored = mngr.restore(step, args=ocp.args.Composite(
        # Without restore_args orbax ignores the abstract shardings and restores the saved ones.
        train_state=ocp.args.PyTreeRestore(abstract, restore_args=ocp.checkpoint_utils.construct_restore_args(abstract)),
        loop=ocp.args.JsonRestore(),
    ))
    trainer.restore(restored["train_state"]["master"], restored["train_state"]["opt_state"], step)
    return restored["loop"]


def snapshot_manager(directory: Path) -> ocp.CheckpointManager:
    """Policy snapshots, one step directory each, all kept."""
    options = ocp.CheckpointManagerOptions(step_format_fixed_length=6)
    return ocp.CheckpointManager(
        Path(directory).resolve(), options=options, item_handlers=ocp.StandardCheckpointHandler()
    )


def load_snapshot(mngr: ocp.CheckpointManager, step: int, sharding: jax.sharding.Sharding) -> dict:
    """Snapshot ``step`` placed on ``sharding``, in its saved dtypes, keyed like ``nnx.to_pure_dict``."""
    abstract = jax.tree.map(
        lambda m: jax.ShapeDtypeStruct(m.shape, m.dtype, sharding=sharding), mngr.item_metadata(step)
    )
    # Orbax stores dict keys as strings; layer indices go back to ints.
    return nnx.restore_int_paths(mngr.restore(step, args=ocp.args.StandardRestore(abstract)))
