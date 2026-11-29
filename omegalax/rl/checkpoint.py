"""Resumable RL state: the trainer's float32 master and optimizer state, and the loop's position."""

from __future__ import annotations

from pathlib import Path

import jax
import orbax.checkpoint as ocp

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
        train_state=ocp.args.PyTreeSave({"master": trainer.master, "opt_state": trainer.opt_state}),
        loop=ocp.args.JsonSave(loop_state),
    ))


def restore(mngr: ocp.CheckpointManager, trainer: Trainer) -> dict:
    """Loads the latest step into ``trainer`` and returns the loop state saved with it."""
    step = mngr.latest_step()
    if step is None:
        raise FileNotFoundError(f"No checkpoint under {mngr.directory}.")
    abstract = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding),
        {"master": trainer.master, "opt_state": trainer.opt_state},
    )
    restored = mngr.restore(step, args=ocp.args.Composite(
        # Without restore_args orbax ignores the abstract shardings and restores the saved ones.
        train_state=ocp.args.PyTreeRestore(abstract, restore_args=ocp.checkpoint_utils.construct_restore_args(abstract)),
        loop=ocp.args.JsonRestore(),
    ))
    trainer.restore(restored["train_state"]["master"], restored["train_state"]["opt_state"], step)
    return restored["loop"]
