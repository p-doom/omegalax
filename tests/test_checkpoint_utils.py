import gc
import tempfile
from pathlib import Path
from unittest import mock

import grain
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from absl.testing import absltest, parameterized
from flax import nnx

from omegalax.models.qwen3_vl.config import make_vl_config
from omegalax.trainers import checkpoint_utils
from omegalax.trainers import text as text_trainer
from omegalax.trainers import vlm as vlm_trainer


class CheckpointUtilsTest(parameterized.TestCase):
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

    @parameterized.named_parameters(
        ("text", text_trainer, "qwen3-smoke", {}),
        ("vlm", vlm_trainer, make_vl_config("qwen3-vl-smoke"), {}),
        (
            "vlm_lora",
            vlm_trainer,
            make_vl_config("qwen3-vl-smoke"),
            {"enable_lora": True, "lora_rank": 4},
        ),
    )
    def test_resume_allocates_only_the_restored_train_state(self, trainer, model, lora):
        rng = np.random.RandomState(0)
        batch = {
            "token_ids_BT": rng.randint(1, 1000, size=(1, 8)).astype(np.int32),
            "attention_mask_BT": np.ones((1, 8), np.int32),
            "loss_mask_BT": np.ones((1, 8), np.int32),
        }

        def run(num_steps, save_dir, resume):
            train_cfg = trainer.TrainConfig(
                seed=0,
                batch_size=1,
                seq_len=8,
                num_steps=num_steps,
                warmup_steps=1,
                print_every=0,
                **lora,
            )
            data_iter = iter(grain.MapDataset.source([batch]).repeat().to_iter_dataset())
            optimizer, _ = trainer.run_sft(
                model,
                train_cfg,
                data_iter,
                save_dir=save_dir,
                save_every=1,
                log_every=0,
                resume=resume,
                tp_size=1,
                fsdp_size=1,
                dp_size=1,
                text_attn_backend="xla",
            )
            return optimizer

        restore = ocp.CheckpointManager.restore
        seen = {}

        def measured_restore(manager, step, args):
            seen["live_bytes"] = sum(a.nbytes for a in jax.live_arrays())
            restored = restore(manager, step, args=args)
            leaves = jax.tree.leaves(restored["train_state"]["optimizer"])
            seen["restored_bytes"] = sum(a.nbytes for a in leaves)
            seen["restored"] = [np.asarray(a) for a in leaves]
            return restored

        with tempfile.TemporaryDirectory() as tmpdir:
            saved = run(1, tmpdir, checkpoint_utils.ResumeMode.NEVER)
            saved_state = [np.asarray(x) for x in jax.tree.leaves(nnx.state(saved))]
            del saved
            gc.collect()
            with mock.patch.object(ocp.CheckpointManager, "restore", measured_restore):
                resumed = run(2, tmpdir, checkpoint_utils.ResumeMode.REQUIRED)
        # Peak during the restore: what was live when it started plus what it allocated.
        live, restored_bytes = seen["live_bytes"], seen["restored_bytes"]
        self.assertLessEqual(live + restored_bytes, 1.1 * restored_bytes, (live, restored_bytes))
        self.assertEqual(len(seen["restored"]), len(saved_state))
        for got, want in zip(seen["restored"], saved_state, strict=True):
            np.testing.assert_array_equal(got, want)
        self.assertEqual(int(resumed.step[...]), 2)


if __name__ == "__main__":
    absltest.main()
