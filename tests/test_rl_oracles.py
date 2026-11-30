"""RL oracles on GPU with real weights: trainer recompute vs engine logprobs, weight sync."""

import asyncio
import dataclasses
import logging
import os

os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")  # cpu: the host-optimizer placement

import jax
from flax import nnx
import numpy as np
from absl.testing import absltest
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from omegalax.engine import Engine, EngineConfig, Request
from omegalax.rl.rollout import RolloutConfig, Sample, rollout_group
from omegalax.rl.trainer import TrainConfig, Trainer
from omegalax.rl.weights import WeightSync, engine_replica, load_causal_lm, sub_mesh
from tests.real_weights import requires_real_weights

# TOLERANCES.md (1): engine vs trainer forward, fixed before any engine optimization.
LOGP_MEAN, LOGP_P99, LOGP_P999 = 0.03, 0.30, 0.70
PROMPT = "Solve: what is the sum of the first 50 odd numbers? Think step by step."


class _ToolTurns:
    """PROMPT, then two tool-style observations rendered like PythonToolEnv's (from the policy's
    ``<|im_end|>`` to the next assistant turn); reward 0."""

    def __init__(self, tok, rng):
        self.tok, self.rng = tok, rng

    def prompt(self, task):
        text = self.tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True, tokenize=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    async def step(self, task, turn, turn_index):
        if turn_index >= 2:
            return None
        text = (f"\n<|im_start|>user\n<tool_response>\nresult {turn_index}: " + "ok " * int(self.rng.integers(10, 100))
                + "</tool_response><|im_end|>\n<|im_start|>assistant\n")
        return self.tok(text, add_special_tokens=False)["input_ids"]

    async def reward(self, task, sample):
        return 0.0


class _CompileLog(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.compiles = []

    def emit(self, record):
        if "Compiling" in record.getMessage():
            self.compiles.append(record.getMessage()[:200])


@requires_real_weights
class RLOracleTest(absltest.TestCase):
    """Trainer on an FSDP mesh of the first ``TRAINER`` devices, one engine of ``ENGINE_TP`` devices after them."""

    MODEL_ID, TRAINER, ENGINE_TP = "Qwen/Qwen3.5-0.8B", 2, 1
    # The smallest lr (of 1e-5, 2e-5, 5e-5, 1e-4) at which a stale engine fails O2 with margin and the stepped
    # policy keeps half its uncertain tokens (test_2); at 5e-5 and 1e-4 two steps collapse it (0.8B and 9B, H100).
    LR = 1e-5

    @classmethod
    def setUpClass(cls):
        devices = jax.devices()
        assert len(devices) >= cls.TRAINER + cls.ENGINE_TP, f"needs {cls.TRAINER + cls.ENGINE_TP} devices"
        path = snapshot_download(cls.MODEL_ID)
        cls.tok = AutoTokenizer.from_pretrained(path)
        eos = cls.tok.convert_tokens_to_ids("<|im_end|>")
        cls.pad = cls.tok.convert_tokens_to_ids("<|endoftext|>")
        model, cfg = load_causal_lm(path, sub_mesh(devices[: cls.TRAINER], 1, cls.TRAINER, 1))
        cls.trainer = Trainer(
            model,
            cfg,
            TrainConfig(
                lr=cls.LR, weight_decay=0.1, adam_b1=0.9, adam_b2=0.98, adam_eps=1e-8,
                max_grad_norm=1.0, eps_low=0.2, eps_high=0.28, tokens_per_microbatch=2560 * cls.TRAINER,
                row_tokens=2560, logit_tile_tokens=4096, pad_id=cls.pad, host_optimizer=False, temperature=1.0,
            ),
        )
        cls.sync = WeightSync(cls.trainer.graphdef, cls.trainer.params)
        engine_mesh = sub_mesh(devices[cls.TRAINER : cls.TRAINER + cls.ENGINE_TP], cls.ENGINE_TP, 1, 1)
        replica = engine_replica(nnx.to_pure_dict(cls.trainer.params), cfg, engine_mesh)
        cls.engine = Engine(
            replica,
            EngineConfig(
                num_pages=256, max_context=4096, decode_steps=8, decode_buckets=(4, 8),
                extend_buckets=(512, 1024, 2048), eos_token_ids=(eos, cls.pad), pad_id=cls.pad,
                max_group=4, max_sessions=8,
            ),
        )
        del replica, model
        cls.engine.start()
        cls.sync.add(cls.engine)

    @classmethod
    def tearDownClass(cls):
        cls.engine.stop()

    def _rollouts(self, seed):
        """One group of four trajectories sampled as in training (rollout_group: T=1, each turn ends at
        EOS, sampled tokens masked in), continued with two tool-style observations."""
        rng = np.random.default_rng(seed)
        env = _ToolTurns(self.tok, rng)
        samples = asyncio.run(rollout_group(self.engine, env, {}, 0, RolloutConfig(4, 1024, 1.0), rng))
        self.assertTrue(all(s.status in ("stop", "length") for s in samples), [s.error for s in samples])
        return samples

    def _errors(self, samples):
        ref = self.trainer.logprobs([s.tokens for s in samples])
        return np.concatenate(
            [np.abs(np.asarray(s.logprobs) - r)[np.asarray(s.mask) == 1] for s, r in zip(samples, ref)]
        )

    def _assert_close(self, errs, what):
        mean, p99, p999 = errs.mean(), np.quantile(errs, 0.99), np.quantile(errs, 0.999)
        print(f"{what}: |engine - trainer| over {errs.size} tokens: mean {mean:.4f} p99 {p99:.4f} "
              f"p99.9 {p999:.4f} max {errs.max():.4f}")
        self.assertLess(mean, LOGP_MEAN)
        self.assertLess(p99, LOGP_P99)
        self.assertLess(p999, LOGP_P999)

    def test_1_engine_logprobs_match_trainer_recompute(self):
        self._assert_close(self._errors(self._rollouts(0)), "oracle 1")

    def test_2_weight_sync_no_compile_and_matching_logprobs(self):
        old = self.sync.snapshot(self.trainer.params)
        # Groups until the batch spans two microbatches; rows hold several samples each.
        samples = []
        while sum(len(s.tokens) for s in samples) < 2 * self.trainer.cfg.tokens_per_microbatch:
            samples += self._rollouts(1 + len(samples))
        adv = [[1.0, -1.0, 0.5, -0.5][i % 4] for i in range(len(samples))]
        print("trainer warmup s", self.trainer.warmup())
        counter = _CompileLog()
        logging.getLogger("jax").addHandler(counter)
        jax.config.update("jax_log_compiles", True)
        try:
            first = self.trainer.step(samples, adv)
            first_compiles = list(counter.compiles)
            print("warmup push", self.sync.push(self.trainer.params, self.trainer.version))
            counter.compiles.clear()
            metrics = self.trainer.step(samples, adv)
            push = self.sync.push(self.trainer.params, self.trainer.version)
            fresh = self._rollouts(2)
        finally:
            jax.config.update("jax_log_compiles", False)
            logging.getLogger("jax").removeHandler(counter)
        print("step", {k: round(v, 4) for k, v in metrics.items()}, "push", push)
        self.assertGreater(first["train/microbatches"], 1)
        # After warmup the first step may only load the AOT-compiled update.
        self.assertTrue(all("_apply_fn" in c for c in first_compiles), first_compiles)
        self.assertEqual(counter.compiles, [])
        self.assertTrue(all(v == 2 for s in fresh for v, m in zip(s.versions, s.mask) if m))
        new_errs = self._errors(fresh)
        self._assert_close(new_errs, "oracle 2 after sync")
        # A collapsed sampler (logp ~ 0 on both sides) would pass O2 trivially.
        logp = lambda ss: np.concatenate([np.asarray(s.logprobs)[np.asarray(s.mask) == 1] for s in ss])
        before, after = logp(samples), logp(fresh)
        print(f"oracle 2 tokens: {after.size}; mean behaviour logp {after.mean():.3f} (before the steps "
              f"{before.mean():.3f}); p < 0.999 on {np.mean(after < -1e-3):.1%} ({np.mean(before < -1e-3):.1%})")
        self.assertGreater(np.mean(after < -1e-3), 0.5 * np.mean(before < -1e-3))
        self.engine.update_weights(old, version=0).result()
        # pad is an EOS id, so it can end a turn inside a trajectory; score() rejects pad: score the prefix before it.
        scored = [s.tokens[: s.tokens.index(self.pad)] if self.pad in s.tokens else s.tokens for s in fresh]
        old_ref = self.engine.score(scored).result()
        old_errs = np.concatenate([
            np.abs(np.asarray(s.logprobs)[1 : len(t)] - r)[np.asarray(s.mask)[1 : len(t)] == 1]
            for s, t, r in zip(fresh, scored, old_ref)
        ])
        print(f"same tokens under the pre-step weights: mean |dlogp| {old_errs.mean():.4f} at lr {self.LR:g}")
        # An engine left on the pre-step weights must fail O2's mean bound, with margin.
        self.assertGreater(old_errs.mean(), 3 * LOGP_MEAN)
        self.sync.push(self.trainer.params, self.trainer.version)

    def test_3_host_optimizer_matches_device_optimizer(self):
        path = snapshot_download(self.MODEL_ID)
        rng = np.random.default_rng(3)
        samples = []
        for L in (300, 700, 500, 900):
            toks = rng.integers(10, 50000, L).tolist()
            samples.append(Sample(0, toks, 50, [0] * 50 + [1] * (L - 50), list(rng.normal(-2, 0.5, L)), [0] * L))
        adv = [1.0, -1.0, 0.5, -0.5]
        states = []
        for host in (False, True):
            model, cfg = load_causal_lm(path, sub_mesh(jax.devices()[: self.TRAINER], 1, self.TRAINER, 1))
            trainer = Trainer(model, cfg, dataclasses.replace(self.trainer.cfg, host_optimizer=host))
            del model
            trainer.warmup()
            m = trainer.step(samples, adv)
            print(f"host_optimizer={host}: step {m['train/seconds']:.2f} s, grad norm {m['train/grad_norm']:.6f}")
            states.append(jax.device_get((trainer.params, trainer.opt_state)))
            del trainer
        # One step from identical params sees identical gradients, so params and Adam moments may differ
        # only by CPU vs GPU float32 rounding. A second step would compare gradients of last-bit-different
        # params, which the bfloat16 forward amplifies into ~1 % gradient noise.
        lr = self.trainer.cfg.lr
        diff = max(float(np.max(np.abs(a - b))) for a, b in zip(jax.tree.leaves(states[0][0]), jax.tree.leaves(states[1][0])))
        print(f"device vs host optimizer after one step: max |dp| {diff:.2e} ({diff / lr:.1e} lr)")
        for a, b in zip(jax.tree.leaves(states[0][0]), jax.tree.leaves(states[1][0])):
            np.testing.assert_allclose(a, b, rtol=5e-7, atol=1e-3 * lr)
        # The two runs' gradients agree only up to the GPU's unordered scatter-add into the (tied)
        # embedding, and the GPU flushes float32 subnormals that the CPU keeps: a moment may differ by
        # 1e-6 of its leaf's largest entry.
        for a, b in zip(jax.tree.leaves(states[0][1]), jax.tree.leaves(states[1][1])):
            np.testing.assert_allclose(a, b, rtol=5e-7, atol=1e-6 * float(np.abs(b).max()))

    def test_5_packed_rows_match_one_sample_per_row(self):
        """The GPU path of packing (Triton attention with k_start, Pallas DeltaNet restarts, bf16): packed
        rows give one-sample-per-row logprobs bitwise and gradients to float32 summation order."""
        rng = np.random.default_rng(5)
        # 640 and 1280 fill whole chunks, so the next segment in their row starts right after a real token.
        tokens = [rng.integers(10, 50000, L).tolist() for L in (1280, 640, 900, 300, 1000, 450, 2000, 128)]
        samples = [Sample(0, t, 32, [0] * 32 + [1] * (len(t) - 32), list(lp), [0] * len(t))
                   for t, lp in zip(tokens, [self.trainer.logprobs([t])[0] for t in tokens])]
        adv = [1.0, -0.5, 0.8, -1.2, 0.6, -0.9, 0.4, -0.3]
        packed = self.trainer.microbatches(samples, adv)
        alone = [self.trainer.microbatches([s], [a])[0] for s, a in zip(samples, adv)]
        self.assertLess(len(packed), len(alone))

        def grads(mbs):
            with jax.set_mesh(self.trainer.mesh):
                acc = self.trainer._zeros(self.trainer.params)
                for mb in mbs:
                    acc, _ = self.trainer._accumulate(self.trainer.params, acc, self.trainer._put(mb), np.float32(1e-4))
            return [np.asarray(g, np.float32) for g in jax.tree.leaves(acc)]

        def max_rel_err(a, b):
            return max(float(np.abs(x - y).max() / np.abs(y).max()) for x, y in zip(a, b))

        reference = grads(alone)
        self.assertLess(max_rel_err(grads(packed), reference), 1e-4)
        # A leak (each row one segment, pads included) moves gradients by ~0.1-1: the check sees it.
        leaky = []
        for mb in packed:
            seg = np.zeros_like(mb["segment_ids"])
            for r, row in enumerate(mb["segment_ids"]):
                seg[r, : np.flatnonzero(row)[-1] + 1 if row.any() else 0] = 1
            leaky.append(dict(mb, segment_ids=seg))
        self.assertGreater(max_rel_err(grads(leaky), reference), 1e-2)
        for t, lp in zip(tokens, self.trainer.logprobs(tokens)):
            np.testing.assert_array_equal(lp, self.trainer.logprobs([t])[0])

    def test_4_rejected_group_fails_every_future(self):
        group = lambda: self.engine.generate(Request([1, 2, 3], np.zeros((4, 2), np.uint32), [1] * 4, [1.0] * 4))
        held = [f.result(timeout=60).session for _ in range(2) for f in group()]
        try:
            for f in group():
                with self.assertRaisesRegex(ValueError, "max_sessions"):
                    f.result(timeout=60)
        finally:
            for session in held:
                self.engine.release(session)


class RLOracle9BTP1Test(RLOracleTest):
    MODEL_ID, TRAINER, ENGINE_TP = "Qwen/Qwen3.5-9B", 4, 1

    def test_3_host_optimizer_matches_device_optimizer(self):
        self.skipTest("9B runs the device optimizer; two 9B trainer states do not fit beside each other.")


class RLOracle9BTP2Test(RLOracle9BTP1Test):
    ENGINE_TP = 2


if __name__ == "__main__":
    absltest.main()
