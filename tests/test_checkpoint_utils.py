import tempfile
from pathlib import Path

import grain
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from absl.testing import absltest

from omegalax.trainers import checkpoint_utils


class CheckpointUtilsTest(absltest.TestCase):
    def test_train_state_restores_into_abstract_shardings(self):
        device = jax.devices()[0]
        saved_sharding = jax.sharding.NamedSharding(
            jax.sharding.Mesh(np.array([device]), ("x",)), jax.sharding.PartitionSpec()
        )
        target_sharding = jax.sharding.SingleDeviceSharding(device)
        with tempfile.TemporaryDirectory() as tmpdir:
            handler_registry = ocp.handlers.DefaultCheckpointHandlerRegistry()
            handler_registry.add(
                "train_state", ocp.args.PyTreeSave, ocp.handlers.PyTreeCheckpointHandler
            )
            handler_registry.add(
                "train_state", ocp.args.PyTreeRestore, ocp.handlers.PyTreeCheckpointHandler
            )
            checkpoint_utils.register_grain_iterator_handler(handler_registry)
            with ocp.CheckpointManager(
                Path(tmpdir) / "ckpt", handler_registry=handler_registry
            ) as manager:
                train_state = {
                    "w": jax.device_put(np.arange(4.0, dtype=np.float32), saved_sharding),
                    "rng": jax.device_put(jax.random.key(7), saved_sharding),
                }
                manager.save(
                    1,
                    args=checkpoint_utils.make_grain_save_args(
                        train_state, iter(grain.MapDataset.range(4).to_iter_dataset())
                    ),
                )
                manager.wait_until_finished()
                abstract_state = {
                    "w": jax.ShapeDtypeStruct((4,), jnp.float32, sharding=target_sharding),
                    "rng": jax.ShapeDtypeStruct(
                        (), jax.random.key(0).dtype, sharding=target_sharding
                    ),
                }
                restored = manager.restore(
                    1,
                    args=checkpoint_utils.make_grain_restore_args(
                        abstract_state, iter(grain.MapDataset.range(4).to_iter_dataset())
                    ),
                )
        state = restored["train_state"]
        self.assertEqual(state["w"].sharding, target_sharding)
        self.assertEqual(state["rng"].sharding, target_sharding)
        np.testing.assert_array_equal(state["w"], np.arange(4.0))
        np.testing.assert_array_equal(
            jax.random.key_data(state["rng"]), jax.random.key_data(jax.random.key(7))
        )


if __name__ == "__main__":
    absltest.main()
