"""CPU tests run attention through XLA: the models' default text backends are GPU kernels."""

from omegalax.models.sharding_runtime import set_attn_backend


def on_xla(model) -> None:
    """Puts every text attention module of ``model`` on tokamax's xla backend."""
    set_attn_backend(model, text_backend="xla")
