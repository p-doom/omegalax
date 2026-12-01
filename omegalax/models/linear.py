"""Linear layers whose weight gradient is float32: x @ w in x's dtype with float32 accumulation; the backward
keeps dW in float32 (rounded to the weight's dtype only at the end), so float32 params get float32 gradients through
microbatch accumulation and the cross-device reduction."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from flax import nnx


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _linear_dot(x, w, dimension_numbers, out_sharding):
    """``x @ w.astype(x.dtype)`` with float32 accumulation, output in ``x.dtype``. The weight
    gradient leaves the backward matmul in float32, so the FSDP reduce-scatter sums float32
    partials (as Megatron's fp32 gradient reduction does) instead of compute-dtype ones."""
    return jax.lax.dot_general(
        x, w.astype(x.dtype), dimension_numbers, preferred_element_type=jnp.float32, out_sharding=out_sharding
    ).astype(x.dtype)


def _linear_dot_fwd(x, w, dimension_numbers, out_sharding):
    if dimension_numbers != (((x.ndim - 1,), (0,)), ((), ())):
        raise ValueError(f"Unsupported Linear dimension numbers {dimension_numbers}.")
    return _linear_dot(x, w, dimension_numbers, out_sharding), (x, w)


def _linear_dot_bwd(dimension_numbers, out_sharding, residuals, g):
    x, w = residuals
    batch = tuple(range(x.ndim - 1))
    dx = jax.lax.dot_general(
        g, w.astype(g.dtype), (((g.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
        out_sharding=jax.typeof(x).sharding,
    ).astype(x.dtype)
    dw = jax.lax.dot_general(
        x, g, ((batch, batch), ((), ())), preferred_element_type=jnp.float32, out_sharding=jax.typeof(w).sharding
    )
    return dx, dw.astype(w.dtype)


_linear_dot.defvjp(_linear_dot_fwd, _linear_dot_bwd)


def _linear_dot_general(lhs, rhs, dimension_numbers, precision=None, out_sharding=None):
    return _linear_dot(lhs, rhs, dimension_numbers, out_sharding)


def _cast_inputs_only(args, *, dtype, **_):
    inputs, kernel, bias = args
    return inputs.astype(dtype), kernel, bias


def Linear(*args, **kwargs) -> nnx.Linear:
    """``nnx.Linear`` whose matmul is ``_linear_dot``; the kernel enters it uncast."""
    return nnx.Linear(*args, dot_general=_linear_dot_general, promote_dtype=_cast_inputs_only, **kwargs)
