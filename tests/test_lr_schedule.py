from absl.testing import absltest, parameterized

from omegalax.trainers.lr_schedule import build_lr_schedule


class BuildLrScheduleTest(parameterized.TestCase):
    @parameterized.parameters(
        ("linear", 0),
        ("linear", 2),
        ("cosine", 0),
        ("wsd", 2),
    )
    def test_always_a_schedule(self, schedule, warmup_steps):
        # Trainers log lr_schedule_fn(step) whatever the schedule.
        fn = build_lr_schedule(
            peak_lr=1e-3, num_steps=10, warmup_steps=warmup_steps, schedule=schedule
        )
        self.assertAlmostEqual(float(fn(warmup_steps)), 1e-3, places=9)


if __name__ == "__main__":
    absltest.main()
