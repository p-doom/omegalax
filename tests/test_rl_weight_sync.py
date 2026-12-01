"""WeightSync on four GPUs: the trainer's FSDP shards on two, an engine on each of the other two. A push
must not hold a copy of the model on a trainer device (RL replicated it in bfloat16 there first: ~7 GiB here,
18 GB at 9B, 54 GB at 27B) and must reach both engines at once."""

import dataclasses
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cuda")

import jax
import numpy as np
from absl.testing import absltest
from flax import nnx

from omegalax.engine import Engine, EngineConfig
from omegalax.rl.weights import WeightSync, engine_replica, sub_mesh
from omegalax.text import api as text_api


class WeightSyncTest(absltest.TestCase):
    def test_push_from_fsdp_shards(self):
        if jax.device_count() != 4:
            self.skipTest("four-device test")
        devices = jax.devices()
        trainer = sub_mesh(devices[:2], 1, 2, 1)
        # Qwen3.5-9B's widths and vocabulary with 8 of its 32 layers: ~14.6 GB of float32 params.
        cfg = dataclasses.replace(
            text_api.resolve_config("qwen3.5-smoke-dense"),
            vocab_size=248_320, hidden_size=4096, intermediate_size=12288, num_hidden_layers=8,
            layer_types=(("linear_attention",) * 3 + ("full_attention",)) * 2,
            num_attention_heads=16, num_key_value_heads=4, head_dim=256, mrope_section=(11, 11, 10),
            linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
            linear_value_head_dim=128,
        )
        with jax.set_mesh(trainer):
            model, cfg = text_api.init_model(cfg, jax.random.key(0), tp_size=1, fsdp_size=2, dp_size=1)
        graphdef, params = nnx.split(model, nnx.Param)
        del model
        sync = WeightSync(graphdef, params)
        ecfg = EngineConfig(num_pages=8, max_context=1024, decode_steps=8, decode_buckets=(1,),
                            extend_buckets=(256,), eos_token_ids=(0,), pad_id=1)
        for d in devices[2:]:
            sync.add(Engine(engine_replica(nnx.to_pure_dict(params), cfg, sub_mesh([d], 1, 1, 1)), ecfg))
        for e in sync.engines:
            e.start()

        def fresh():  # new arrays per push, as after a trainer step
            with jax.set_mesh(trainer):
                return jax.block_until_ready(jax.tree.map(lambda x: x * 1.0, params))

        sync.push(fresh(), 1)  # compiles the cuts and assemblies
        pushed = fresh()
        # Lift what is live on the trainer devices above every earlier peak, so the push's shows.
        ballast, before = [], []
        for d in devices[:2]:
            stats = d.memory_stats()
            ballast.append(jax.device_put(np.zeros(stats["peak_bytes_in_use"] - stats["bytes_in_use"] + 2**30, np.uint8), d))
            before.append(d.memory_stats()["bytes_in_use"])
        t = time.perf_counter()
        sync.push(pushed, 2)
        jax.block_until_ready([e._state for e in sync.engines])
        seconds = time.perf_counter() - t
        grew = max(d.memory_stats()["peak_bytes_in_use"] - b for d, b in zip(devices[:2], before))
        for e in sync.engines:
            e.stop()
        print(f"push to 2 engines: {seconds:.2f} s; trainer devices grew by {grew / 2**30:.2f} GiB")
        self.assertLess(seconds, 1.0)
        # The largest leaf's bfloat16 pieces for both engines (embedding, head: 1 GiB each per
        # trainer device and engine), not a bfloat16 copy of the model (~7 GiB per device).
        self.assertLess(grew, 2.5 * 2**30)


if __name__ == "__main__":
    absltest.main()
