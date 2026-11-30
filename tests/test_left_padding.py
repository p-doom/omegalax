"""Pads are segment 0, so a left-padded row computes its unpadded hidden states at the real tokens."""

import dataclasses
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from omegalax.models.sharding_runtime import set_attn_backend
from omegalax.text import api as text_api
from omegalax.vlm import api as vlm_api

PAD_ID = 0
T = 16
PADS = (3, 0)


class LeftPaddingTest(parameterized.TestCase):
    @parameterized.named_parameters(
        ("qwen3", text_api, "qwen3-smoke", jnp.float32),
        ("qwen3_moe", text_api, "qwen3-smoke-moe", jnp.float32),
        ("qwen3_5", text_api, "qwen3.5-smoke", jnp.float32),
        # bf16 too: pads shifting the real tokens' positions changes bf16 rope rounding.
        ("qwen3_5_bf16", text_api, "qwen3.5-smoke", jnp.bfloat16),
        ("qwen3_vl", vlm_api, "qwen3-vl-smoke", jnp.float32),
        ("qwen3_vl_moe", vlm_api, "qwen3-vl-smoke-moe", jnp.float32),
    )
    def test_pads_are_invisible(self, api, model_id, dtype):
        if jax.default_backend() != "cpu":
            # On a GPU, tokamax's xla attention runs at the default (TF32) precision, whose
            # rounding depends on the row length; the GPU kernels are checked on GPU instead.
            self.skipTest("exact on CPU only")
        # f32 elsewhere: bf16 matmul rounding makes "same hidden states" only a loose check.
        cfg = dataclasses.replace(api.resolve_config(model_id), dtype=dtype)
        model, cfg = api.init_model(cfg, jax.random.key(0), tp_size=1, fsdp_size=1, dp_size=1)
        set_attn_backend(model, text_backend="xla")

        rng = np.random.RandomState(0)
        rows = [rng.randint(1, 1000, T - pads).astype(np.int32) for pads in PADS]
        padded_BT = np.stack([np.pad(row, (pads, 0)) for row, pads in zip(rows, PADS)])
        hidden_BTD, _ = api.forward(model, jnp.asarray(padded_BT), PAD_ID, cfg)
        alone = [api.forward(model, jnp.asarray(row[None]), PAD_ID, cfg)[0] for row in rows]

        for b, (alone_TD, pads) in enumerate(zip(alone, PADS)):
            np.testing.assert_allclose(
                np.asarray(hidden_BTD[b, pads:], np.float32),
                np.asarray(alone_TD[0], np.float32),
                atol=1e-5,
                rtol=1e-5,
            )


if __name__ == "__main__":
    absltest.main()
