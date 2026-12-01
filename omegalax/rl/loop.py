"""Asynchronous GRPO control loop: bounded rollout-ahead, one optimizer step per batch."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

import numpy as np

from omegalax.rl.rollout import Env, Renderer, RolloutConfig, group_advantages, rollout_group, summarize
from omegalax.rl.trainer import Trainer
from omegalax.rl.weights import WeightSync


@dataclasses.dataclass(frozen=True)
class LoopConfig:
    """A group launches when (i) fewer than ``rollout_groups`` groups are in rollout (generating or in a
    tool call) and (ii) fewer than ``max_untrained`` groups are untrained, the
    batch being formed or trained included. The batch at step ``v`` takes every untrained group launched
    while the engines held a version ``<= v - max_staleness`` (due; it waits for them), then completed
    groups in launch order until it holds ``groups_per_step``; groups still in rollout carry over.
    So no trained token is more than ``max_staleness`` versions old, no group is dropped for
    staleness, untrained groups never exceed (ii) and a batch exceeds ``groups_per_step`` only when
    more due groups than that are left. ``max_staleness = 0`` is synchronous: batches are consecutive
    launch-order runs.

    ``groups_per_step <= max_untrained <= (max_staleness + 1) * groups_per_step`` bounds the backlog apart
    from the hard bound: a large ``max_staleness`` keeps long tool calls from becoming due (the trainer
    waits on due groups), a small ``max_untrained`` keeps the completed backlog, and so the typical
    staleness, small. ``max_untrained = (max_staleness + 1) * groups_per_step`` is policy P."""

    num_steps: int
    groups_per_step: int
    rollout_groups: int
    max_staleness: int
    max_untrained: int
    rollout: RolloutConfig
    seed: int
    eval_every: int
    eval_samples: int
    eval_concurrency: int
    dump_every: int
    save_every: int
    ckpt_every: int

    def __post_init__(self):
        hi = (self.max_staleness + 1) * self.groups_per_step
        if not self.groups_per_step <= self.max_untrained <= hi:
            raise ValueError(f"max_untrained={self.max_untrained} must be in [groups_per_step, {hi}].")


# The loop state a run that does not resume starts from.
# ``next_gid``: the oldest group not yet consumed; ``consumed_above``: groups after it already consumed.
FRESH = {"next_gid": 0, "consumed_above": [], "dropped_error": 0, "wall_s": 0.0}


def jsonl_tasks(path: str, seed: int) -> Iterator[dict]:
    """Rows of ``path`` in a fresh seeded permutation per epoch, forever."""
    rows = [json.loads(line) for line in open(path)]
    rng = np.random.default_rng(seed)
    while True:
        for i in rng.permutation(len(rows)):
            yield rows[i]


async def evaluate(engines, env: Env, renderer: Renderer, tasks: list[dict], cfg: RolloutConfig, samples_per_task: int,
                   slots: list[asyncio.Semaphore], rng) -> dict:
    """``samples_per_task`` samples per task (one group), concurrent with training: task ``i`` runs on
    engine ``i % len(engines)`` under a permit of that engine's ``slots[i % len(engines)]``. Reports
    the mean reward and its standard error over tasks."""
    group = dataclasses.replace(cfg, group_size=samples_per_task)

    async def one(i, task):
        async with slots[i % len(engines)]:
            return await rollout_group(engines[i % len(engines)], env, renderer, task, -1, group, rng)

    t0 = time.perf_counter()
    groups = await asyncio.gather(*(one(i, t) for i, t in enumerate(tasks)))
    samples = [s for g in groups for s in g]
    ok = [s for s in samples if s.status != "error"]
    per_task = [np.mean([s.reward for s in g if s.status != "error"]) for g in groups if any(s.status != "error" for s in g)]
    versions = [v for s in ok for v, m in zip(s.versions, s.mask) if m]
    return {
        "eval/reward": float(np.mean([s.reward for s in ok])),
        "eval/reward_se": float(np.std(per_task, ddof=1) / np.sqrt(len(per_task))),
        "eval/samples": len(ok),
        "eval/errors": len(samples) - len(ok),
        "eval/response_len": float(np.mean([len(s.tokens) - s.prompt_len for s in ok])),
        "eval/truncated_frac": float(np.mean([s.status == "length" for s in ok])),
        "eval/version_min": min(versions),
        "eval/version_max": max(versions),
        "eval/seconds": time.perf_counter() - t0,
    }


def _engine_totals(engines) -> np.ndarray:
    keys = ("decode_s", "extend_s", "decode_tokens", "decode_row_steps", "extend_tokens", "decode_calls",
            "evict_idle", "evict_waiting", "evicted_tokens")
    return np.asarray([sum(e.stats[k] for e in engines) for k in keys], np.float64)


async def run(trainer: Trainer, engines, sync: WeightSync, env: Env, renderer: Renderer, tasks: Iterator[dict],
              eval_tasks: list[dict], cfg: LoopConfig, log, dump, save, checkpoint, start: dict):
    """Trains from ``trainer.version`` to ``cfg.num_steps``; ``log`` receives each step's metrics and
    each evaluation (started before the first step and after every ``eval_every`` steps), ``dump`` the
    trained samples of every ``dump_every``-th step, ``save`` the policy (``sync.snapshot`` output, host arrays) after
    every ``save_every``-th step and ``checkpoint`` the loop state after every ``ckpt_every``-th
    (0: never). ``start`` is a loop state: groups consumed, dropped counts and training wall clock.
    Groups launched but not consumed at a checkpoint are not saved; a resumed run regenerates them."""
    G = cfg.groups_per_step
    ready: asyncio.Queue = asyncio.Queue()
    freed = asyncio.Event()  # a group left rollout or the untrained set, or a step's batch was pushed
    load = [0] * len(engines)
    rng = np.random.default_rng([cfg.seed, trainer.version])
    running = set()
    train_thread = ThreadPoolExecutor(1, thread_name_prefix="trainer")
    loop = asyncio.get_running_loop()

    async def one_group(gid, task, e):
        # Env and reward failures are recorded per sample; anything raised here is fatal and is
        # re-raised by the consumer.
        try:
            result = await rollout_group(engines[e], env, renderer, task, gid, cfg.rollout, rng)
        except Exception as exc:
            result = exc
        load[e] -= 1
        freed.set()
        await ready.put((gid, result))

    def admitted():
        return sum(load) < cfg.rollout_groups and len(launched) + in_batch < cfg.max_untrained

    async def produce():
        for gid, task in enumerate(itertools.islice(tasks, start["next_gid"], None), start["next_gid"]):
            if gid in skip:
                continue
            while True:
                freed.clear()
                if admitted():
                    break
                await freed.wait()
            # Every token of the group is sampled at this version or later.
            launched[gid] = pushed
            # The engine with the fewest groups in rollout, so rollout_groups splits evenly.
            e = int(np.argmin(load))
            load[e] += 1
            t = asyncio.create_task(one_group(gid, task, e))
            running.add(t)
            t.add_done_callback(running.discard)

    def train(batch):
        nonlocal pushed
        samples = [s for g in batch for s in g]
        advantages = [a for g in batch for a in group_advantages([s.reward for s in g])]
        metrics = trainer.step(samples, advantages)
        metrics.update(sync.push(trainer.params, trainer.version))
        pushed = trainer.version
        if cfg.save_every and trainer.version % cfg.save_every == 0:
            t = time.perf_counter()
            save(trainer.version, sync.snapshot(trainer.params))
            metrics["save_s"] = time.perf_counter() - t
        if cfg.ckpt_every and trainer.version % cfg.ckpt_every == 0:
            t = time.perf_counter()
            checkpoint({"next_gid": watermark, "consumed_above": sorted(consumed_above), "dropped_error": dropped,
                        "wall_s": t - t_start})
            metrics["ckpt_s"] = time.perf_counter() - t
        return metrics

    # Evaluations can outlast eval_every steps; one budget per engine for all of them keeps every
    # engine's session count within the bound scripts/train_rl.py checks against max_sessions.
    eval_slots = [asyncio.Semaphore(cfg.eval_concurrency // cfg.eval_samples // len(engines)) for _ in engines]

    async def eval_at(step):
        start = time.perf_counter() - t_start
        metrics = await evaluate(engines, env, renderer, eval_tasks, cfg.rollout, cfg.eval_samples, eval_slots, rng)
        log({"eval_step": step, "eval/start_wall_s": start, **metrics})

    t_start = time.perf_counter() - start["wall_s"]
    first = trainer.version
    evals = [asyncio.create_task(eval_at(first))]
    # The trainer compiles on its own thread while the first groups are generated.
    warmup = loop.run_in_executor(train_thread, trainer.warmup)
    pushed = trainer.version  # engines start at the trainer's version (scripts/train_rl.py pushes it)
    launched, done = {}, {}  # launched and not consumed: gid -> version pushed at launch; completed: gid -> group
    in_batch = 0  # groups of the batch being formed or trained
    watermark, consumed_above, skip = start["next_gid"], set(start["consumed_above"]), set(start["consumed_above"])
    producer = asyncio.create_task(produce())
    occupancy = []  # per second: groups generating on each engine, completed groups awaiting a batch

    async def sample_occupancy():
        while True:
            occupancy.append((list(load), len(done) + ready.qsize()))
            await asyncio.sleep(1.0)

    sampler = asyncio.create_task(sample_occupancy())
    dropped = start["dropped_error"]
    errors = []

    def consume(gid):
        nonlocal watermark
        del launched[gid]
        consumed_above.add(gid)
        while watermark in consumed_above:
            consumed_above.remove(watermark)
            watermark += 1
        return done.pop(gid)

    def receive(item):
        gid, result = item
        if isinstance(result, Exception):
            raise result
        done[gid] = result

    totals0, t_prev = _engine_totals(engines), time.perf_counter()
    for step in range(first, cfg.num_steps):
        t_wait = time.perf_counter()
        batch, due_waits, due_wait_s = [], 0, 0.0
        while True:
            while not ready.empty():
                receive(ready.get_nowait())
            # Due groups first (all of them: the next step could no longer train them within max_staleness),
            # then completed groups in launch order up to G; groups still in rollout carry over.
            v = trainer.version
            due = [g for g in sorted(launched) if launched[g] + cfg.max_staleness <= v]
            take = due[:1] or ([next((g for g in sorted(launched) if g in done), None)] if len(batch) < G else [])
            if not take:
                break
            if take[0] not in done:
                t = time.perf_counter()
                receive(await ready.get())
                if due:
                    due_waits += 1
                    due_wait_s += time.perf_counter() - t
                continue
            group = consume(take[0])
            if any(s.status == "error" for s in group):
                dropped += 1
                errors += [s.error for s in group if s.error][:1]
                freed.set()
                continue
            batch.append(group)
            in_batch += 1
        wait_s = time.perf_counter() - t_wait
        newest = max(s.group for g in batch for s in g[:1])
        samples = [s for g in batch for s in g]
        lags = np.asarray([trainer.version - v for s in samples for v, m in zip(s.versions, s.mask) if m])
        group_lags = [trainer.version - min(v for s in g for v, m in zip(s.versions, s.mask) if m) for g in batch]
        rewards = np.asarray([[s.reward for s in g] for g in batch])
        if (step + 1) % cfg.dump_every == 0:
            dump(step + 1, samples)
        metrics = await loop.run_in_executor(train_thread, train, batch)
        if step == first:
            metrics["train/warmup_s"] = await warmup
        in_batch = 0
        freed.set()
        now = time.perf_counter()
        totals = _engine_totals(engines)
        decode_s, extend_s, decode_tokens, row_steps, extend_tokens, decode_calls, *_ = totals - totals0
        evictions = totals[6:]
        occupancy.append((list(load), len(done) + ready.qsize()))  # a step shorter than the sampling period
        metrics.update(summarize(samples))
        metrics.update(env.stats())
        metrics.update({
            "step": step + 1,
            "version": trainer.version,
            "wall_s": now - t_start,
            "step_s": now - t_prev,
            "trainer_wait_s": wait_s,
            # Completed groups left for a later batch, and launched groups older than this batch's newest
            # that it carried over (in flight); waits on a due group.
            "groups/finished_ahead": len(done),
            "groups/carried_over": sum(g < newest for g in launched),
            "groups/due_waits": due_waits,
            # Wall seconds this batch was blocked on due groups only.
            "groups/due_wait_s": due_wait_s,
            "groups/trained": len(batch),
            "groups/untrained": len(launched),
            "staleness/mean": float(lags.mean()),
            "staleness/max": int(lags.max()),
            # Groups of this batch by the lag of their oldest token: [lag 0, lag 1, ...].
            "staleness/groups": np.bincount(group_lags).tolist(),
            "groups/zero_variance": int(np.sum(rewards.std(axis=1) == 0)),
            "groups/dropped_error": dropped,
            "engine/busy_frac": (decode_s + extend_s) / (len(engines) * (now - t_prev)),
            "engine/extend_frac": extend_s / max(decode_s + extend_s, 1e-9),
            "engine/decode_tokens_per_s": decode_tokens / (now - t_prev),
            "engine/decode_occupancy": decode_tokens / max(row_steps, 1.0),
            # Rows of the decode bucket per call (live or not); occupancy is the live share of them.
            "engine/decode_rows_per_call": row_steps / max(decode_calls * engines[0].cfg.decode_steps, 1.0),
            "engine/extend_tokens_per_s": extend_tokens / (now - t_prev),
            "engine/evict_idle": int(evictions[0]),
            "engine/evict_waiting": int(evictions[1]),
            "engine/evicted_tokens": int(evictions[2]),
            "groups/outstanding": len(running) + ready.qsize(),
            # Means over the step's per-second samples: groups in rollout per engine (generating or in a tool
            # call) and completed groups waiting for a batch; both hold in-flight slots.
            "groups/generating_per_engine": np.mean([o[0] for o in occupancy], axis=0).round(1).tolist(),
            "groups/awaiting_batch": round(float(np.mean([o[1] for o in occupancy])), 1),
        })
        totals0, t_prev = totals, now
        occupancy.clear()
        log(metrics)
        if (step + 1) % cfg.eval_every == 0:
            evals.append(asyncio.create_task(eval_at(step + 1)))
        if errors:
            print(f"step {step + 1} sample errors (first): {errors[:3]}", flush=True)
            errors.clear()
    producer.cancel()
    sampler.cancel()
    await asyncio.gather(*evals)
    for t in list(running):
        t.cancel()
    train_thread.shutdown()
