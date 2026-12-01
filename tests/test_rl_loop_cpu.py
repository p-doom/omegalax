"""The asynchronous loop on CPU with fake engines, trainer and rollouts (omegalax.rl.loop.LoopConfig's policy):
no trained token is more than max_staleness versions old, no group is dropped except failed ones, untrained
groups never exceed (max_staleness + 1) * groups_per_step, failed groups at a steady rate do not stall the
loop, due groups that pile up grow the batch within that bound, and max_staleness 0 is synchronous."""

import asyncio
import itertools
import time
import types

import numpy as np
from absl.testing import absltest

from omegalax.rl import loop
from omegalax.rl.rollout import RolloutConfig, Sample

GROUP_SIZE = 2


class _World:
    """Fake engines, trainer, weight sync and rollouts sharing one engine weight version."""

    def __init__(self, step_s):
        self.step_s = step_s
        self.engine_version = 0
        self.started = {}  # gid -> engine version when its rollout started
        self.failed = set()
        self.trained = []  # per step: (trainer version, [(gid, oldest token version)])
        self.untrained_max = 0  # untrained groups (started, not trained, not failed) seen at any start
        self.version, self.params = 0, None
        self.engines = [types.SimpleNamespace(
            cfg=types.SimpleNamespace(decode_steps=1),
            stats=dict.fromkeys(("decode_s", "extend_s", "decode_tokens", "decode_row_steps", "extend_tokens",
                                 "decode_calls", "evict_idle", "evict_waiting", "evicted_tokens"), 0.0),
        ) for _ in range(2)]

    def warmup(self):
        return 0.0

    def step(self, samples, advantages):
        time.sleep(self.step_s)
        oldest = lambda s: min(v for v, m in zip(s.versions, s.mask) if m)
        self.trained.append((self.version, [(s.group, oldest(s)) for s in samples[::GROUP_SIZE]]))
        self.version += 1
        return {}

    def push(self, params, version):
        self.engine_version = version
        return {}

    def stats(self):
        return {}

    async def rollout_group(self, engine, env, renderer, task, group, cfg, rng):
        first = self.engine_version
        if group >= 0:
            self.started[group] = first
            trained = sum(len(g) for _, g in self.trained)
            self.untrained_max = max(self.untrained_max, len(self.started) - trained - len(self.failed))
        await asyncio.sleep(task["delay"])
        status = "error" if task.get("fail") else "stop"
        if status == "error":
            self.failed.add(group)
        return [Sample(group, [1, 2, 3], 1, [0, 1, 1], [0.0] * 3, [-1, first, self.engine_version], turns=1,
                       status=status, reward=None if task.get("fail") else float(rng.integers(2)),
                       error="injected" if task.get("fail") else "") for _ in range(cfg.group_size)]


def _run(tasks, steps, G, R, max_staleness, step_s=0.005, timeout=60.0, max_untrained=None):
    world = _World(step_s)
    cfg = loop.LoopConfig(
        num_steps=steps, groups_per_step=G, rollout_groups=R, max_staleness=max_staleness,
        max_untrained=(max_staleness + 1) * G if max_untrained is None else max_untrained,
        rollout=RolloutConfig(GROUP_SIZE, 16, 1.0), seed=0, eval_every=1000, eval_samples=1, eval_concurrency=2,
        dump_every=1000, save_every=0, ckpt_every=0,
    )
    metrics = []
    original = loop.rollout_group
    loop.rollout_group = world.rollout_group
    try:
        asyncio.run(asyncio.wait_for(loop.run(world, world.engines, world, world, world, tasks, [{"delay": 0.0}], cfg,
                                              metrics.append, None, None, None, loop.FRESH), timeout))
    finally:
        loop.rollout_group = original
    return world, [m for m in metrics if "step" in m]


class FeedTest(absltest.TestCase):
    def test_stragglers_carry_over_within_the_bounds(self):
        G, R, eta, steps = 4, 8, 2, 15
        # Mostly short rollouts, faster than the trainer (a completed backlog builds up); every seventh group
        # straggles for several trainer steps.
        tasks = ({"delay": 0.3 if i % 7 == 3 else 0.002 * (i % 5)} for i in itertools.count())
        world, metrics = _run(tasks, steps, G, R, eta, step_s=0.03)
        trained = [gid for _, groups in world.trained for gid, _ in groups]
        self.assertEqual(len(trained), len(set(trained)), "a group was trained twice")
        self.assertGreater(sum(m["groups/carried_over"] for m in metrics), 0, "no batch carried a group over")
        for version, groups in world.trained:
            for gid, oldest in groups:
                self.assertLessEqual(version - oldest, eta)
        # A group started at version u is due at u + eta at the latest: every such group is trained.
        due = {g for g, u in world.started.items() if u + eta <= steps - 1}
        self.assertEqual(due - set(trained), set())
        self.assertLessEqual(world.untrained_max, (eta + 1) * G)

    def test_max_untrained_bounds_the_backlog_apart_from_max_staleness(self):
        G, R, eta, U, steps = 4, 8, 4, 8, 15
        # Rollouts far faster than the trainer, plus stragglers: under policy P (max_untrained = (eta + 1) * G)
        # the completed backlog fills that bound; a smaller max_untrained caps it at U and cuts the typical
        # staleness, while stragglers still train within max_staleness.
        tasks = lambda: ({"delay": 0.3 if i % 11 == 5 else 0.001} for i in itertools.count())
        lags = {}
        for u in ((eta + 1) * G, U):
            world, _ = _run(tasks(), steps, G, R, eta, step_s=0.03, max_untrained=u)
            self.assertLessEqual(world.untrained_max, u)
            lags[u] = [version - oldest for version, groups in world.trained for _, oldest in groups]
            self.assertLessEqual(max(lags[u]), eta)
            trained = [gid for _, groups in world.trained for gid, _ in groups]
            self.assertEqual(len(trained), len(set(trained)), "a group was trained twice")
        self.assertGreater(world.untrained_max, U - G)  # the bound binds
        self.assertLess(np.mean(lags[U]), np.mean(lags[(eta + 1) * G]) - 1)
        for bad in (G - 1, (eta + 1) * G + 1):
            with self.assertRaises(ValueError):
                _run(tasks(), 1, G, R, eta, max_untrained=bad)

    def test_max_staleness_zero_is_synchronous(self):
        G = 4
        tasks = ({"delay": 0.002 * (i % 5)} for i in itertools.count())
        world, _ = _run(tasks, 10, G, G, 0)
        batches = [[gid for gid, _ in groups] for _, groups in world.trained]
        self.assertEqual(batches, [list(range(i * G, (i + 1) * G)) for i in range(10)])
        self.assertTrue(all(version == oldest for version, groups in world.trained for _, oldest in groups))

    def test_failed_groups_do_not_stall(self):
        G, R, eta, steps = 4, 8, 2, 60  # >> eta * G steps at one failed group in three
        tasks = ({"delay": 0.001 * (i % 4), "fail": i % 3 == 1} for i in itertools.count())
        world, metrics = _run(tasks, steps, G, R, eta)
        self.assertEqual(len(world.trained), steps)
        self.assertTrue(all(len(groups) >= G for _, groups in world.trained))
        self.assertGreater(metrics[-1]["groups/dropped_error"], steps)
        self.assertLessEqual(world.untrained_max, (eta + 1) * G)

    def test_due_pile_up_grows_the_batch_within_the_bound(self):
        G, R, eta = 2, 6, 2
        # Version 0 launches six groups; groups 2-5 straggle until they are due together at step 2.
        delays = [0.001, 0.001, 0.4, 0.4, 0.4, 0.4]
        tasks = ({"delay": delays[i] if i < len(delays) else 0.001} for i in itertools.count())
        world, metrics = _run(tasks, 6, G, R, eta)
        sizes = [len(groups) for _, groups in world.trained]
        self.assertGreater(max(sizes), G, sizes)
        # Step 3 (version 2) waits on the four stragglers due together.
        self.assertGreater(metrics[2]["groups/due_wait_s"], 0.1)
        self.assertEqual(metrics[0]["groups/due_wait_s"], 0.0)
        self.assertLessEqual(max(sizes), (eta + 1) * G)
        for version, groups in world.trained:
            for gid, oldest in groups:
                self.assertLessEqual(version - oldest, eta)


if __name__ == "__main__":
    absltest.main()
