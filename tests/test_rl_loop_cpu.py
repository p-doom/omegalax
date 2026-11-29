"""The asynchronous loop on CPU with fake engines, trainer and rollouts: with max_staleness > rollout_ahead
a batch carries straggling groups over instead of waiting for them, no group is dropped and no trained token
is more than max_staleness versions old; with max_staleness 0 batches are consecutive launch-order runs."""

import asyncio
import itertools
import time
import types

import numpy as np
from absl.testing import absltest

from omegalax.rl import loop
from omegalax.rl.rollout import RolloutConfig, Sample

G, GROUP_SIZE, STEPS, AHEAD = 4, 2, 12, 2


class _World:
    """Fake engines, trainer, weight sync and rollouts sharing one engine weight version."""

    def __init__(self):
        self.engine_version = 0
        self.started = {}  # gid -> engine version when its rollout started
        self.trained = []  # per step: (trainer version, [(gid, oldest token version)])
        self.version, self.params = 0, None
        self.engines = [types.SimpleNamespace(
            cfg=types.SimpleNamespace(decode_steps=1),
            stats=dict.fromkeys(("decode_s", "extend_s", "decode_tokens", "decode_row_steps", "extend_tokens",
                                 "decode_calls", "evict_idle", "evict_waiting", "evicted_tokens"), 0.0),
        )]

    def warmup(self):
        return 0.0

    def step(self, samples, advantages):
        time.sleep(0.005)
        oldest = lambda s: min(v for v, m in zip(s.versions, s.mask) if m)
        self.trained.append((self.version, [(s.group, oldest(s)) for s in samples[::GROUP_SIZE]]))
        self.version += 1
        return {}

    def push(self, params, version):
        self.engine_version = version
        return {}

    def stats(self):
        return {}

    async def rollout_group(self, engine, env, task, group, cfg, rng):
        first = self.engine_version
        if group >= 0:
            self.started[group] = first
        await asyncio.sleep(task["delay"])
        versions = [-1, first, self.engine_version]
        return [Sample(group, [1, 2, 3], 1, [0, 1, 1], [0.0] * 3, versions, turns=1, status="stop",
                       reward=float(rng.integers(2))) for _ in range(cfg.group_size)]


def _run(max_staleness):
    world = _World()
    # Mostly short rollouts; every seventh group straggles for several trainer steps.
    tasks = ({"delay": 0.15 if i % 7 == 3 else 0.002 * (i % 5)} for i in itertools.count())
    cfg = loop.LoopConfig(
        num_steps=STEPS, groups_per_step=G, rollout_ahead=AHEAD, max_staleness=max_staleness,
        rollout=RolloutConfig(GROUP_SIZE, 16, 1.0), seed=0, eval_every=1000, eval_samples=1, eval_concurrency=1,
        dump_every=1000, save_every=0, ckpt_every=0,
    )
    metrics = []
    original = loop.rollout_group
    loop.rollout_group = world.rollout_group
    try:
        asyncio.run(loop.run(world, world.engines, world, world, tasks, [{"delay": 0.0}], cfg, metrics.append,
                             None, None, None, loop.FRESH))
    finally:
        loop.rollout_group = original
    return world, [m for m in metrics if "step" in m]


class CarryOverTest(absltest.TestCase):
    def test_stragglers_carry_over_within_the_staleness_bound(self):
        eta = AHEAD + 1
        world, metrics = _run(eta)
        trained = [gid for _, groups in world.trained for gid, _ in groups]
        self.assertEqual(len(trained), len(set(trained)), "a group was trained twice")
        self.assertGreater(sum(m["groups/carried_over"] for m in metrics), 0, "no batch carried a group over")
        for version, groups in world.trained:
            for gid, oldest in groups:
                self.assertLessEqual(version - oldest, eta)
        # A group started at version u is due at u + eta at the latest: every such group is trained.
        due = {g for g, u in world.started.items() if u + eta <= STEPS - 1}
        self.assertEqual(due - set(trained), set())

    def test_max_staleness_zero_is_launch_order(self):
        world, metrics = _run(0)
        batches = [[gid for gid, _ in groups] for _, groups in world.trained]
        self.assertEqual(batches, [list(range(i * G, (i + 1) * G)) for i in range(STEPS)])
        self.assertEqual(sum(m["groups/carried_over"] for m in metrics), 0)


if __name__ == "__main__":
    absltest.main()
