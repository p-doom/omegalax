import jax
import jax.numpy as jnp
import optax
from absl.testing import absltest
from flax import nnx

from omegalax.trainers.optim import MixedPrecisionOptimizer


class _Model(nnx.Module):
    def __init__(self):
        self.bf16 = nnx.Param(jnp.ones((4, 4), jnp.bfloat16))
        self.fp32 = nnx.Param(jnp.ones((4,), jnp.float32))


def _float_dtypes(optimizer):
    return [
        x.dtype
        for x in jax.tree.leaves(nnx.state(optimizer.opt_state))
        if jnp.issubdtype(x.dtype, jnp.floating)
    ]


class MixedPrecisionOptimizerTest(absltest.TestCase):
    def test_state_is_fp32_from_init(self):
        model = _Model()
        tx = optax.MultiSteps(optax.adamw(1e-3), every_k_schedule=1)
        optimizer = MixedPrecisionOptimizer(model, tx, wrt=nnx.Param)
        self.assertEqual(set(_float_dtypes(optimizer)), {jnp.dtype(jnp.float32)})
        optimizer.update(nnx.state(model, nnx.Param))
        self.assertEqual(set(_float_dtypes(optimizer)), {jnp.dtype(jnp.float32)})
        self.assertEqual(model.bf16.dtype, jnp.bfloat16)


if __name__ == "__main__":
    absltest.main()
