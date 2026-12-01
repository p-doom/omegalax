"""text_api.load_pretrained: the text model of a Qwen3.5 checkpoint equals the full model's text part, bitwise, and
the vision weights are never part of it."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np
from absl.testing import absltest
from flax import nnx
from huggingface_hub import snapshot_download

from omegalax.models.qwen3_5 import Qwen3_5ForCausalLM, create_qwen3_5_from_safetensors
from omegalax.text import api as text_api
from tests.real_weights import requires_real_weights


@requires_real_weights
class TextLoadPretrainedTest(absltest.TestCase):
    def test_qwen3_5_text_model_matches_the_full_models_text_part(self):
        path = snapshot_download("Qwen/Qwen3.5-0.8B")
        mesh = jax.make_mesh((1, 1, 1), ("tp", "fsdp", "dp"), devices=jax.devices()[:1])
        with jax.set_mesh(mesh):
            model, cfg = text_api.load_pretrained(path)
            full, full_cfg = create_qwen3_5_from_safetensors(path)
        self.assertIsInstance(model, Qwen3_5ForCausalLM)
        self.assertEqual(cfg, full_cfg.text_config)
        text = nnx.to_pure_dict(nnx.state(model))
        reference = {k: v for k, v in nnx.to_pure_dict(nnx.state(full)).items() if k != "vision"}
        self.assertNotIn("vision", text)
        flat, ref_flat = (dict(jax.tree_util.tree_flatten_with_path(t)[0]) for t in (text, reference))
        self.assertEqual(flat.keys(), ref_flat.keys())
        for key, x in flat.items():
            np.testing.assert_array_equal(np.asarray(x), np.asarray(ref_flat[key]), err_msg=jax.tree_util.keystr(key))


if __name__ == "__main__":
    absltest.main()
