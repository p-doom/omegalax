"""DeltaNet depthwise conv: the forward is unchanged, and the weight gradient of a bfloat16 conv on an FSDP-2 mesh of
forced CPU devices is a float32 sum (vs a float64 sum of the same bfloat16 products)."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

from omegalax.models.qwen3_5.deltanet import _causal_depthwise_conv1d


class ConvWeightGradTest(absltest.TestCase):
    def test_weight_gradient_is_a_float32_sum_across_devices(self):
        mesh = jax.make_mesh((2,), ("fsdp",), axis_types=(AxisType.Explicit,))
        rng = np.random.default_rng(0)
        x = np.asarray(rng.normal(size=(4, 64, 256)), jnp.bfloat16)
        w = (rng.normal(size=(64, 4)) / 4).astype(np.float32)
        r = np.asarray(rng.normal(size=(4, 64, 256)), jnp.bfloat16)
        with jax.set_mesh(mesh):
            xs = jax.device_put(x, NamedSharding(mesh, P("fsdp", None, None)))
            ws = jax.device_put(w, NamedSharding(mesh, P(None, None)))
            seg = jax.device_put(np.ones((4, 256), np.int32), NamedSharding(mesh, P("fsdp", None)))
            conv = lambda x, w: _causal_depthwise_conv1d(x, w, seg)  # one segment per row

            def grads(conv):
                return jax.grad(lambda w: jnp.sum(conv(xs, w).astype(jnp.float32) * r))(ws)

            def autodiff_conv(x, w):
                w = w.astype(x.dtype)
                pad = jnp.pad(x, ((0, 0), (0, 0), (3, 0)))
                return sum(w[None, :, k : k + 1] * pad[:, :, k : k + x.shape[2]] for k in range(4))

            dw = grads(conv)
            dw_bf16 = grads(autodiff_conv)
            np.testing.assert_array_equal(conv(xs, ws), autodiff_conv(xs, ws))
        x64, r64 = np.asarray(x, np.float64), np.asarray(r, np.float64)
        pad = np.pad(x64, ((0, 0), (0, 0), (3, 0)))
        ref = np.stack([np.einsum("bct,bct->c", r64, pad[:, :, k : k + 256]) for k in range(4)], axis=1)
        err = lambda a: np.abs(np.asarray(a, np.float64) - ref).max() / np.abs(ref).max()
        self.assertEqual(dw.dtype, jnp.float32)
        self.assertLess(err(dw), 1e-6)
        self.assertGreater(err(dw_bf16), 1e-4)


if __name__ == "__main__":
    absltest.main()
