"""The trainers reject a row length mosaic_gpu's segment attention cannot tile, before any step."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from absl.testing import absltest

from omegalax.models.qwen3.config import make_config
from omegalax.models.qwen3_vl.config import make_vl_config
from omegalax.trainers import text as text_trainer
from omegalax.trainers import vlm as vlm_trainer

MESH = dict(tp_size=1, fsdp_size=1, dp_size=1)


class RowLengthTest(absltest.TestCase):
    def test_text_trainer(self):
        # Qwen3's default text attention backend is mosaic_gpu.
        with self.assertRaisesRegex(ValueError, "multiple of 128"):
            text_trainer.run_sft(
                make_config("qwen3-smoke"), text_trainer.TrainConfig(seq_len=64), iter(()), **MESH
            )

    def test_vlm_trainer(self):
        with self.assertRaisesRegex(ValueError, "multiple of 128"):
            vlm_trainer.run_sft(
                make_vl_config("qwen3-vl-smoke"),
                vlm_trainer.TrainConfig(seq_len=64),
                iter(()),
                text_attn_backend="mosaic_gpu",
                **MESH,
            )


if __name__ == "__main__":
    absltest.main()
