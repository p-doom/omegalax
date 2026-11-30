"""Rollout engine against the trainer forward and HF transformers (GPU, real weights)."""

import collections
import dataclasses
import logging
import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("JAX_PLATFORMS", "cuda")

import jax
import jax.numpy as jnp
import numpy as np
import torch
from absl.testing import absltest
from flax import nnx
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from omegalax.distributed.mesh import mesh_rules
from omegalax.engine import Engine, EngineConfig, Request, fit_num_pages
from omegalax.engine.engine import _inference_layout, _key, _put, _put_many
from omegalax.text import api as text_api
from omegalax.models.qwen3.loader import create_qwen3_from_safetensors
from omegalax.models.qwen3_5.loader import create_qwen3_5_from_safetensors
from omegalax.models.qwen3_5.model import Qwen3_5ForCausalLM
from omegalax.models.sharding_runtime import _finalize_q_shardings
from tests.real_weights import requires_real_weights

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PROMPTS = [
    "Write a Python function that checks whether a string is a palindrome, with tests.",
    "Explain how a B-tree insertion splits nodes.",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
    "List three differences between TCP and UDP.",
]
# Fixed before optimizing the engine; see the noise floor of trainer attention backends.
LOGP_MEAN, LOGP_P99, LOGP_P999 = 0.03, 0.30, 0.70
NEAR_TIE_MARGIN = 1.0


class _CompileLog(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.compiles = []

    def emit(self, record):
        if "Compiling" in record.getMessage():
            self.compiles.append(record.getMessage()[:300])


def _keys(rng, n):
    return rng.integers(0, 2**32, size=(n, 2), dtype=np.uint32)


def _qwen3_5_causal_lm(path, tp):
    vlm, cfg = create_qwen3_5_from_safetensors(path, tp_size=tp, fsdp_size=1, dp_size=1)
    mesh = jax.tree.leaves(nnx.state(vlm))[0].sharding.mesh
    text_cfg = text_api.align_config_to_mesh(cfg.text_config, mesh)
    with mesh_rules(mesh):
        abstract = nnx.eval_shape(lambda: Qwen3_5ForCausalLM(text_cfg, rngs=nnx.Rngs(0)))
    state = nnx.state(abstract)
    params = nnx.to_pure_dict(nnx.state(vlm))
    del params["vision"]
    nnx.replace_by_pure_dict(state, params)
    model = nnx.merge(nnx.graphdef(abstract), state)
    _finalize_q_shardings(model, mesh)
    return model


def _smoke_model():
    """Random-init Qwen3 smoke model; the extend kernel needs head_dim % 64 == 0."""
    cfg = dataclasses.replace(text_api.resolve_config("qwen3-smoke"), head_dim=64)
    return text_api.init_model(cfg, jax.random.key(0), tp_size=1, fsdp_size=1, dp_size=1)[0]


def _engine(model, cfg, mesh=None):
    """Builds the engine on a fresh thread, under ``mesh`` or none: the loaders leave their mesh
    set on the calling thread, which would hide any dependence of the engine on it."""

    def build():
        if mesh is not None:
            with jax.set_mesh(mesh):
                return Engine(model, cfg)
        assert jax.sharding.get_abstract_mesh().empty
        return Engine(model, cfg)

    with ThreadPoolExecutor(1) as pool:
        return pool.submit(build).result()


class _EngineTest:
    """Runs with tensor parallelism over all visible devices; each class covers one TP size."""

    MODEL_ID: str
    TP = 1

    @classmethod
    def setUpClass(cls):
        if jax.device_count() != cls.TP:
            raise unittest.SkipTest(f"needs {cls.TP} visible devices")
        cls.path = snapshot_download(cls.MODEL_ID)
        cls.tok = AutoTokenizer.from_pretrained(cls.path)
        cls.model = cls.load(cls.path, cls.TP)
        eos = cls.tok.convert_tokens_to_ids("<|im_end|>")
        end = cls.tok.convert_tokens_to_ids("<|endoftext|>")
        cls.cfg = EngineConfig(
            num_pages=48,
            max_context=4096,
            decode_steps=8,
            decode_buckets=(1, 2, 4),
            extend_buckets=(256, 512, 1024),
            eos_token_ids=(eos, end),
            # Outside the vocabulary: a sampled <|endoftext|> must stay scoreable.
            pad_id=cls.model.output_weight().shape[1],
            max_group=4,
            max_sessions=16,
        )
        cls.engine = _engine(cls.model, cls.cfg)
        cls.engine.start()

    @classmethod
    def tearDownClass(cls):
        cls.engine.stop()

    def _chat(self, text):
        return self.tok.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            enable_thinking=True,
            return_dict=True,
        )["input_ids"]

    def _rollouts(self, rng, turns):
        """A group of 4 sessions sharing a prompt, then tool-style continuations."""
        prompt = self._chat(PROMPTS[0])
        futures = self.engine.generate(
            Request(prompt, _keys(rng, 4), [97, 130, 64, 160], [1.0] * 4, stop_at_eos=False)
        )
        seqs, scored = {}, {}
        for f in futures:
            c = f.result()
            seqs[c.session] = prompt + c.tokens
            scored[c.session] = [(len(prompt) + i, lp) for i, lp in enumerate(c.logprobs)]
        for turn in range(turns):
            tool = self.tok(
                f"<|im_end|>\n<|im_start|>user\n<tool_response>\nturn {turn}: "
                + "ok " * int(rng.integers(20, 300))
                + "</tool_response><|im_end|>\n<|im_start|>assistant\n"
            )["input_ids"]
            futures = []
            for sid in seqs:
                seqs[sid] += tool
                futures += self.engine.generate(
                    Request(tool, _keys(rng, 1), [int(rng.integers(1, 200))], [1.0], session=sid)
                )
            for f in futures:
                c = f.result()
                base = len(seqs[c.session])
                seqs[c.session] += c.tokens
                scored[c.session] += [(base + i, lp) for i, lp in enumerate(c.logprobs)]
        return seqs, scored

    def _logp_errors(self, seqs, scored):
        ref = self.engine.score(list(seqs.values())).result()
        errs = []
        for (sid, _), ref_T in zip(seqs.items(), ref):
            errs += [abs(lp - ref_T[pos - 1]) for pos, lp in scored[sid]]
        return np.asarray(errs)

    def _assert_logp_close(self, errs):
        mean, p99, p999 = errs.mean(), np.quantile(errs, 0.99), np.quantile(errs, 0.999)
        print(
            f"logprob |engine - trainer| over {errs.size} tokens: "
            f"mean {mean:.4f} p99 {p99:.4f} p99.9 {p999:.4f} max {errs.max():.4f}"
        )
        self.assertLess(mean, LOGP_MEAN)
        self.assertLess(p99, LOGP_P99)
        self.assertLess(p999, LOGP_P999)

    def test_logprobs_match_trainer_forward(self):
        self.engine.stats.clear()
        seqs, scored = self._rollouts(np.random.default_rng(0), turns=3)
        print(dict(self.engine.stats))
        self.assertGreater(self.engine.stats["evict_idle"] + self.engine.stats["evict_waiting"], 0)
        self._assert_logp_close(self._logp_errors(seqs, scored))
        for sid in seqs:
            self.engine.release(sid)

    def test_forked_groups_share_extends(self):
        """Forked groups submitted while the engine is busy share one extend, though together they
        carry more forks than max_group, and decode in more sessions than the largest bucket."""
        rng = np.random.default_rng(3)
        n = self.cfg.max_group - 1
        prompts = [self._chat(text) for text in PROMPTS[:3]]
        self.engine.stats.clear()
        busy = self.engine.generate(
            Request(self._chat(PROMPTS[3]), _keys(rng, 1), [200], [1.0], stop_at_eos=False)
        )
        # The groups arrive while the busy request decodes, so only their extends are counted.
        while self.engine.stats["extend_calls"] == 0:
            time.sleep(0.01)
        self.engine.stats.clear()
        groups = [
            self.engine.generate(Request(p, _keys(rng, n), [96] * n, [1.0] * n, stop_at_eos=False))
            for p in prompts
        ]
        seqs, scored = {}, {}
        for prompt, futures in zip([self._chat(PROMPTS[3]), *prompts], [busy, *groups]):
            for f in futures:
                c = f.result()
                seqs[c.session] = prompt + c.tokens
                scored[c.session] = [(len(prompt) + i, lp) for i, lp in enumerate(c.logprobs)]
        print(dict(self.engine.stats))
        # One extend for every group: only tokens and rows split extends (6 forks > max_group 4).
        self.assertEqual(self.engine.stats["extend_calls"], 1)
        self._assert_logp_close(self._logp_errors(seqs, scored))
        for sid in seqs:
            self.engine.release(sid)

    def test_update_weights_no_recompile(self):
        old_params = nnx.to_pure_dict(nnx.state(self.model))

        def perturb(x):
            noise = jax.random.normal(jax.random.key(0), x.shape, jnp.float32) * 0.05 * jnp.std(x)
            # Replicated, so that under TP the engine has to reshard what it receives.
            return jax.device_put((x + noise).astype(x.dtype), NamedSharding(x.sharding.mesh, P()))

        new_params = jax.tree.map(perturb, old_params)
        jax.block_until_ready(new_params)
        # A trainer forward on a new thread, as in RL: each thread's first tokamax op adds a
        # context to JAX's jit cache key.
        mesh = jax.tree.leaves(old_params)[0].sharding.mesh
        tokens = jnp.zeros((1, 128), jnp.int32)

        def trainer_forward():
            with jax.set_mesh(mesh):
                nnx.eval_shape(lambda: self.model(tokens, jnp.ones_like(tokens), None, None))

        with ThreadPoolExecutor(1) as pool:
            pool.submit(trainer_forward).result()
        rng = np.random.default_rng(2)
        counter = _CompileLog()
        logging.getLogger("jax").addHandler(counter)
        jax.config.update("jax_log_compiles", True)
        try:
            self.engine.update_weights(new_params, version=7).result()
            # Prompts of 100, 300 and 700 tokens extend in buckets 256, 512 and 1024; n forks
            # decode in bucket n.
            for n, length in zip(self.cfg.decode_buckets, (100, 300, 700)):
                prompt = rng.integers(10, 50000, length).tolist()
                futures = self.engine.generate(
                    Request(prompt, _keys(rng, n), [9] * n, [1.0] * n, stop_at_eos=False)
                )
                for f in futures:
                    self.engine.release(f.result().session)
            seqs, scored = self._rollouts(np.random.default_rng(1), turns=1)
        finally:
            jax.config.update("jax_log_compiles", False)
            logging.getLogger("jax").removeHandler(counter)
        self.assertEqual(counter.compiles, [])
        new_errs = self._logp_errors(seqs, scored)
        self._assert_logp_close(new_errs)
        self.engine.update_weights(old_params, version=0).result()
        old_errs = self._logp_errors(seqs, scored)
        print(f"same tokens under the old weights: mean |dlogp| {old_errs.mean():.3f}")
        self.assertGreater(old_errs.mean(), 5 * new_errs.mean())
        for sid in seqs:
            self.engine.release(sid)

    def test_greedy_matches_hf_until_near_tie(self):
        hf = self.HF_CLASS.from_pretrained(self.path, dtype=torch.float32).cuda().eval()
        rng = np.random.default_rng(2)
        for text in PROMPTS:
            prompt = self._chat(text)
            with torch.no_grad():
                out = hf.generate(
                    torch.tensor([prompt]).cuda(),
                    max_new_tokens=96,
                    do_sample=False,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
            hf_tokens = out.sequences[0, len(prompt) :].tolist()
            top2 = torch.stack(out.logits)[:, 0].topk(2, dim=-1).values
            margins = (top2[:, 0] - top2[:, 1]).cpu().numpy()
            near_tie = next((t for t, m in enumerate(margins) if m < NEAR_TIE_MARGIN), len(margins))
            c = self.engine.generate(Request(prompt, _keys(rng, 1), [96], [1e-4]))[0].result()
            agree = next(
                (t for t, (a, b) in enumerate(zip(c.tokens, hf_tokens)) if a != b),
                min(len(c.tokens), len(hf_tokens)),
            )
            print(f"first near-tie {near_tie}, tokens agree for {agree} of {len(hf_tokens)}")
            self.assertEqual(c.tokens[:near_tie], hf_tokens[:near_tie])
            self.engine.release(c.session)
        del hf
        torch.cuda.empty_cache()


class AmbientMeshTest(absltest.TestCase):
    """The engine depends on no mesh context: none set, or another one (the trainer's)."""

    def test_construction(self):
        if jax.device_count() != 1:
            self.skipTest("single-device test")
        foreign = jax.make_mesh((1,), ("x",))
        for name in ("qwen3-smoke", "qwen3.5-smoke-dense"):
            model, _ = text_api.init_model(
                name, jax.random.key(0), tp_size=1, fsdp_size=1, dp_size=1
            )
            cfg = EngineConfig(
                num_pages=8,
                max_context=1024,
                decode_steps=8,
                decode_buckets=(1,),
                extend_buckets=(256,),
                eos_token_ids=(0,),
                pad_id=1,
            )
            for mesh in (None, foreign):
                with self.subTest(model=name, mesh=mesh):
                    _engine(model, cfg, mesh)


class EvictionTest(absltest.TestCase):
    """Random-init model, page pool far below the working set: forks, tail evictions of idle
    and waiting sessions and re-extends must leave every logprob consistent with the trainer."""

    def test_logprobs_under_eviction(self):
        if jax.device_count() != 1:
            self.skipTest("single-device test")
        model = _smoke_model()
        cfg = EngineConfig(
            num_pages=40,
            max_context=4096,
            decode_steps=8,
            decode_buckets=(4, 8, 16),
            extend_buckets=(256, 512, 1024),
            eos_token_ids=(5,),
            pad_id=model.lm_head.kernel.shape[1],
            max_group=4,
            max_sessions=32,
        )
        engine = _engine(model, cfg)
        engine.start()

        def rollout(seed):
            rng = np.random.default_rng(seed)
            prompt = rng.integers(10, 1000, size=int(rng.integers(30, 200))).tolist()
            max_new = [int(x) for x in rng.integers(1, 80, 4)]
            futures = engine.generate(
                Request(prompt, _keys(rng, 4), max_new, [1.0] * 4, stop_at_eos=False)
            )
            out = []
            for f in futures:
                c = f.result()
                seq, scored = (
                    prompt + c.tokens,
                    [(len(prompt) + i, lp) for i, lp in enumerate(c.logprobs)],
                )
                for _ in range(6):
                    tool = rng.integers(10, 1000, size=int(rng.integers(5, 120))).tolist()
                    seq += tool
                    req = Request(
                        tool,
                        _keys(rng, 1),
                        [int(rng.integers(1, 80))],
                        [1.0],
                        session=c.session,
                        stop_at_eos=False,
                    )
                    c = engine.generate(req)[0].result()
                    scored += [(len(seq) + i, lp) for i, lp in enumerate(c.logprobs)]
                    seq += c.tokens
                out.append((seq, scored))
            return out

        with ThreadPoolExecutor(4) as pool:
            results = [r for rs in pool.map(rollout, range(4)) for r in rs]
        stats = dict(engine.stats)
        ref = engine.score([seq for seq, _ in results]).result()
        engine.stop()
        errs = np.asarray(
            [abs(lp - r[pos - 1]) for (_, scored), r in zip(results, ref) for pos, lp in scored]
        )
        print(stats, f"mean {errs.mean():.4f} max {errs.max():.4f} over {errs.size} tokens")
        self.assertGreater(stats["evict_idle"], 0)
        self.assertLess(errs.mean(), LOGP_MEAN)
        self.assertLess(np.quantile(errs, 0.999), LOGP_P999)


class KVPressureTest(absltest.TestCase):
    """Random-init model, working set ~6x the page pool, near-zero tool waits: admitted turns
    keep their pages, so decodes run side by side instead of evicting each other's tails."""

    def test_decode_concurrency_under_kv_pressure(self):
        if jax.device_count() != 1:
            self.skipTest("single-device test")
        model = _smoke_model()
        cfg = EngineConfig(
            num_pages=128,
            max_context=8192,
            decode_steps=8,
            decode_buckets=(4, 8, 16),
            extend_buckets=(256, 512, 1024),
            eos_token_ids=(5,),
            pad_id=model.lm_head.kernel.shape[1],
            max_group=4,
            max_sessions=32,
        )
        engine = _engine(model, cfg)
        engine.start()
        turn_contexts = []

        def rollout(seed):
            rng = np.random.default_rng(seed)
            new, session, length = rng.integers(10, 1000, size=200).tolist(), None, 0
            for _ in range(9):
                length += len(new)
                turn_contexts.append(length)
                max_new = [int(rng.integers(100, 300))]
                req = Request(new, _keys(rng, 1), max_new, [1.0], session, stop_at_eos=False)
                c = engine.generate(req)[0].result()
                session, length = c.session, length + len(c.tokens)
                new = rng.integers(10, 1000, size=int(rng.integers(100, 200))).tolist()

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(rollout, range(16)))
        stats = dict(engine.stats)
        engine.stop()
        concurrency = stats["decode_tokens"] / (stats["decode_calls"] * cfg.decode_steps)
        print(stats, f"decode concurrency {concurrency:.2f}")
        # Decodes evicting the tails of sessions mid-extend held this at 1.3.
        self.assertGreater(concurrency, 2.5)
        # An admitted turn is extended at most once: its context, padded per extend item.
        self.assertGreater(stats["evict_idle"] + stats["evict_waiting"], 0)
        self.assertLessEqual(stats["extend_tokens"], sum(turn_contexts) + 128 * len(turn_contexts))


class OverlapTest(absltest.TestCase):
    """Decode call n + 1 is queued before call n's results are read. A turn that samples EOS
    runs at most one more call, masked; aborts and continuations right after a completion reuse
    pages and slots while that call is in flight, and every logprob stays consistent with the
    trainer."""

    def test_eos_turns_and_aborts(self):
        if jax.device_count() != 1:
            self.skipTest("single-device test")
        model = _smoke_model()
        vocab = model.lm_head.kernel.shape[1]
        cfg = EngineConfig(
            num_pages=64,
            max_context=4096,
            decode_steps=8,
            decode_buckets=(4, 8, 16),
            extend_buckets=(256, 512, 1024),
            eos_token_ids=tuple(range(10, vocab, 16)),  # turns end by EOS after ~16 tokens
            pad_id=vocab,
            max_group=4,
            max_sessions=32,
        )
        engine = _engine(model, cfg)
        engine.start()

        def rollout(seed):
            rng = np.random.default_rng(seed)
            seq = rng.integers(10, 1000, size=int(rng.integers(30, 200))).tolist()
            scored, reasons, session, new = [], [], None, seq
            for turn in range(6):
                req = Request(new, _keys(rng, 1), [200], [1.0], session)
                c = engine.generate(req)[0].result()
                reasons.append(c.finish_reason)
                scored += [(len(seq) + i, lp) for i, lp in enumerate(c.logprobs)]
                seq, session = seq + c.tokens, c.session
                if turn % 2:
                    # A long continuation, aborted while its decode calls are in flight; the
                    # session's pages and slot go back to the pool.
                    tool = rng.integers(10, 1000, size=20).tolist()
                    long = Request(tool, _keys(rng, 1), [1000], [1.0], session, stop_at_eos=False)
                    future = engine.generate(long)[0]
                    time.sleep(0.05)
                    engine.abort([session])
                    reasons.append(future.result().finish_reason)
                    break
                new = rng.integers(10, 1000, size=int(rng.integers(5, 120))).tolist()
                seq += new
            return seq, scored, reasons

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(rollout, range(8)))
        stats = dict(engine.stats)
        ref = engine.score([seq for seq, _, _ in results]).result()
        engine.stop()
        reasons = collections.Counter(r for _, _, rs in results for r in rs)
        errs = np.asarray(
            [abs(lp - r[pos - 1]) for (_, scored, _), r in zip(results, ref) for pos, lp in scored]
        )
        print(stats, dict(reasons), f"mean {errs.mean():.4f} over {errs.size} tokens")
        self.assertGreater(reasons["stop"], 0)
        self.assertGreater(stats["decode_masked_rows"], 0)
        # An EOS turn runs at most one masked call; an aborted turn at most two (both in flight).
        self.assertLessEqual(stats["decode_masked_rows"], reasons["stop"] + 2 * reasons["abort"])
        # Row-steps split into tokens, bucket padding, masked rows and steps after a turn ended.
        K = cfg.decode_steps
        pad = stats["decode_row_steps"] - K * stats["decode_rows"]
        tail = K * (stats["decode_rows"] - stats["decode_masked_rows"]) - stats["decode_tokens"]
        self.assertGreaterEqual(pad, 0)
        self.assertGreaterEqual(tail, 0)
        # Sessions per call split into decoding rows, turns waiting for an extend, and idle.
        self.assertGreaterEqual(stats["decode_turns"], stats["decode_rows"])
        self.assertGreaterEqual(stats["decode_sessions"], stats["decode_turns"])
        self.assertLess(errs.mean(), LOGP_MEAN)
        self.assertLess(np.quantile(errs, 0.999), LOGP_P999)


class SettlementTest(absltest.TestCase):
    """Every future of a request settles exactly once: the forks' futures of a rejected group,
    turns in flight at stop, and commands still queued when the engine thread fails."""

    def setUp(self):
        if jax.device_count() != 1:
            self.skipTest("single-device test")
        self.model = _smoke_model()
        self.cfg = EngineConfig(
            num_pages=64,
            max_context=2048,
            decode_steps=8,
            decode_buckets=(4,),
            extend_buckets=(256,),
            eos_token_ids=(5,),
            pad_id=self.model.lm_head.kernel.shape[1],
            max_group=4,
            max_sessions=4,
        )
        self.engine = _engine(self.model, self.cfg)
        self.engine.start()
        self.rng = np.random.default_rng(0)
        self.prompt = self.rng.integers(10, 1000, 100).tolist()

    def _group(self, max_new):
        keys = _keys(self.rng, 4)
        return self.engine.generate(Request(self.prompt, keys, [max_new] * 4, [1.0] * 4))

    def _failed(self, futures, kind):
        for f in futures:
            self.assertIsInstance(f.exception(timeout=60), kind)

    def test_rejected_group_fails_every_future(self):
        first = self._group(16)
        sessions = [f.result(timeout=60).session for f in first]
        self._failed(self._group(self.cfg.max_context), ValueError)
        # The first group still holds every session slot.
        self._failed(self._group(16), ValueError)
        for sid in sessions:
            self.engine.release(sid)
        self.engine.stop()

    def test_stop_and_failure_settle_pending_futures(self):
        in_flight = self._group(1000)
        self.engine.stop()
        self._failed(in_flight, RuntimeError)
        with self.assertRaises(RuntimeError):
            self._group(16)
        self.engine = _engine(self.model, self.cfg)
        self.engine.start()
        params = nnx.to_pure_dict(nnx.state(self.model))
        params["lm_head"]["kernel"] = jnp.zeros((1, 1))
        # Compiling the first score of this shape keeps the engine thread busy while the rest
        # queue behind the update that kills it.
        busy = self.engine.score([self.prompt * 8] * 16)
        bad = self.engine.update_weights(params, version=1)
        queued = [self.engine.score([self.prompt]), *self._group(16)]
        self.assertEqual(len(busy.result(timeout=120)), 16)
        self._failed([bad], ValueError)
        self._failed(queued, ValueError)


class PoolSizingTest(absltest.TestCase):
    """fit_num_pages gives the KV pool what the weights leave, less a push's staging, the largest
    program's temp buffers and a margin; the engine then serves and takes a push while decoding.
    A budget that cannot hold one max_context session raises."""

    def test_pool_fills_the_budget(self):
        if jax.device_count() != 1 or jax.devices()[0].memory_stats() is None:
            self.skipTest("single-device test with memory statistics")
        # DeltaNet layers (whose per-slot state the pool shares memory with), in shapes the GPU
        # kernels take: head_dim % 64 == 0 (extend), head_k_dim == head_v_dim (fused decode).
        cfg = dataclasses.replace(
            text_api.resolve_config("qwen3.5-smoke"),
            head_dim=64,
            mrope_section=(4, 2, 2),
            linear_key_head_dim=32,
        )
        model = text_api.init_model(cfg, jax.random.key(0), tp_size=1, fsdp_size=1, dp_size=1)[0]
        engine_cfg = EngineConfig(
            num_pages=0,
            max_context=2048,
            decode_steps=8,
            decode_buckets=(4,),
            extend_buckets=(256,),
            eos_token_ids=(0,),
            pad_id=1,
            max_group=4,
            max_sessions=8,
        )
        stats = jax.devices()[0].memory_stats()
        free = stats["bytes_limit"] - stats["bytes_in_use"]
        with self.assertRaises(ValueError):
            fit_num_pages(model, engine_cfg, margin_bytes=free)
        # All but ~4 GiB of the free memory goes to the margin, so the pool stays small.
        margin = free - (4 << 30)
        pages = fit_num_pages(model, engine_cfg, margin_bytes=margin)
        engine = _engine(model, dataclasses.replace(engine_cfg, num_pages=pages))
        engine.start()
        pools = [x for pair in engine._pools for x in pair]
        page = sum(x.nbytes for x in pools if x.shape[0] != engine_cfg.max_sessions + 2) / pages
        used = sum(x.nbytes for x in pools)
        largest = max(x.nbytes for x in jax.tree.leaves(nnx.state(model)))
        temp = engine._program_temp_bytes()
        budget = free - engine_cfg.push_bucket_bytes - largest - temp - margin
        self.assertLessEqual(used, budget)
        self.assertGreater(used, budget - page)
        rng = np.random.default_rng(0)
        decoding = engine.generate(
            Request([5, 6, 7], _keys(rng, 2), [64] * 2, [1.0] * 2, stop_at_eos=False)
        )
        engine.update_weights(nnx.to_pure_dict(nnx.state(model)), 1).result()
        self.assertEqual([len(f.result().tokens) for f in decoding], [64, 64])
        engine.stop()


class EngineLifetimeTest(absltest.TestCase):
    """A dropped Engine is freed by reference counting alone, so the state it holds goes with it
    (fit_num_pages' throwaway Engines must not pin the model's state through a later warmup)."""

    def test_freed_without_the_cyclic_gc(self):
        import gc
        import weakref

        engine = Engine(_smoke_model(), EngineConfig(
            num_pages=8, max_context=256, decode_steps=8, decode_buckets=(4,), extend_buckets=(256,),
            eos_token_ids=(0,), pad_id=1, max_group=4, max_sessions=4,
        ))
        ref = weakref.ref(engine)
        gc.disable()
        try:
            del engine
            self.assertIsNone(ref())
        finally:
            gc.enable()


class InPlacePushTest(absltest.TestCase):
    """A push writes every leaf into its live buffer (donated), bitwise the cast of the pushed
    params, and no decode call is dispatched while it runs: all leaves change version between
    the same two decode calls."""

    def test_push_writes_in_place(self):
        if jax.device_count() != 1:
            self.skipTest("single-device test")
        model = _smoke_model()
        cfg = EngineConfig(
            num_pages=64,
            max_context=1024,
            decode_steps=8,
            decode_buckets=(4,),
            extend_buckets=(256,),
            eos_token_ids=(0,),
            pad_id=1,
            max_group=4,
            max_sessions=8,
            push_bucket_bytes=1 << 20,
        )
        engine = _engine(model, cfg)
        inside, overlaps = [False], []
        set_weights, decode_call = engine._set_weights, engine._decode_call

        def set_weights_spy(*args):
            inside[0] = True
            try:
                return set_weights(*args)
            finally:
                inside[0] = False

        def decode_call_spy(*args):
            overlaps.append(inside[0])
            return decode_call(*args)

        engine._set_weights, engine._decode_call = set_weights_spy, decode_call_spy
        engine.start()
        rng = np.random.default_rng(0)
        prompt = rng.integers(10, 1000, 50).tolist()
        decoding = engine.generate(
            Request(prompt, _keys(rng, 4), [600] * 4, [1.0] * 4, stop_at_eos=False)
        )
        params = nnx.to_pure_dict(nnx.state(model))
        for version in (1, 2, 3):
            old = list(engine._state)
            buffers = [x.unsafe_buffer_pointer() for x in old]
            pushed = jax.tree.map(lambda x: x * (1.0 + 0.01 * version), params)
            engine.update_weights(pushed, version).result()
            self.assertTrue(all(x.is_deleted() for x in old))
            self.assertEqual([x.unsafe_buffer_pointer() for x in engine._state], buffers)
        for f in decoding:
            f.result()
        abstract = jax.tree.leaves(engine._abstract)
        for path, x in jax.tree_util.tree_flatten_with_path(pushed)[0]:
            i = engine._index[_key(path)]
            want = engine._to_inference[i](_put(x, abstract[i].sharding, abstract[i].dtype))
            self.assertTrue(bool(jnp.array_equal(engine._state[i], want)))
        engine.stop()
        self.assertGreater(len(overlaps), 0)
        self.assertFalse(any(overlaps))


class PeakMemoryTest(absltest.TestCase):
    """A weight push writes into the live buffers: device memory peaks at what is live before
    the push (the received params and the state), not one more inference state on top (9B at TP1
    ran out of memory there)."""

    def test_update_weights_peak(self):
        if jax.device_count() != 1:
            self.skipTest("single-device test")
        # 2 layers and a 1M-token vocabulary: ~8 GB of f32 params, a ~6 GB inference state.
        cfg = dataclasses.replace(
            text_api.resolve_config("qwen3-smoke"), head_dim=64, emb_dim=1024, vocab_size=1 << 20
        )
        model = text_api.init_model(cfg, jax.random.key(0), tp_size=1, fsdp_size=1, dp_size=1)[0]
        specs = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding),
            nnx.to_pure_dict(nnx.state(model)),
        )
        engine = _engine(
            model,
            EngineConfig(
                num_pages=8,
                max_context=1024,
                decode_steps=8,
                decode_buckets=(1,),
                extend_buckets=(256,),
                eos_token_ids=(0,),
                pad_id=1,
            ),
        )
        engine.start()
        del model
        state_bytes = sum(x.nbytes for x in engine._state)
        params = jax.tree.map(lambda s: jnp.full(s.shape, 0.01, s.dtype, device=s.sharding), specs)
        jax.block_until_ready(params)
        device = jax.devices()[0]
        stats = device.memory_stats()
        # Lift what is live above every earlier peak (model init, warmup), so the push's shows.
        ballast = jnp.zeros(stats["peak_bytes_in_use"] - stats["bytes_in_use"] + 2**30, jnp.uint8)
        ballast.block_until_ready()
        before = device.memory_stats()["bytes_in_use"]
        engine.update_weights(params, version=1).result()
        peak = device.memory_stats()["peak_bytes_in_use"]
        engine.stop()
        print(
            f"inference state {state_bytes / 2**30:.2f} GiB; live before the push "
            f"{before / 2**30:.2f} GiB; peak {peak / 2**30:.2f} GiB"
        )
        self.assertLess(peak - before, state_bytes / 2)


def _nine_b():
    """Qwen3.5-9B's shapes, all 32 layers (a push's cost scales with its leaf count, not only its
    bytes): ~36 GB of float32 params."""
    return dataclasses.replace(
        text_api.resolve_config("qwen3.5-smoke-dense"),
        vocab_size=248_320,
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=32,
        layer_types=(("linear_attention",) * 3 + ("full_attention",)) * 8,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        mrope_section=(11, 11, 10),
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )


def _engine_replica(params: dict, cfg, mesh) -> Qwen3_5ForCausalLM:
    """``params`` (any layout) as a Qwen3.5 text model on ``mesh`` in the engine's inference
    dtypes, the way RL builds its engines."""
    cfg = text_api.align_config_to_mesh(cfg, mesh)
    with mesh_rules(mesh):
        abstract = nnx.eval_shape(lambda: Qwen3_5ForCausalLM(cfg, rngs=nnx.Rngs(0)))
        specs = jax.tree.leaves(nnx.get_partition_spec(nnx.state(abstract)))
    state = jax.tree.map(lambda x: x, nnx.state(abstract))
    nnx.replace_by_pure_dict(state, params)
    layout = _inference_layout(abstract, state, mesh.shape["tp"])
    leaves = [
        _put(x, NamedSharding(mesh, spec), dtype)
        for x, spec, (dtype, _, _) in zip(jax.tree.leaves(state), specs, layout)
    ]
    model = nnx.merge(nnx.graphdef(abstract), jax.tree.unflatten(jax.tree.structure(state), leaves))
    _finalize_q_shardings(model, mesh)
    return model


class WeightPushTest(absltest.TestCase):
    """Weight pushes from RL's trainer: float32 params FSDP-sharded over two devices, engines in
    inference dtypes on the other two. ``jax.device_put`` copies such arrays through the host
    (no source shard has a target shard's index); RL therefore replicated the whole model in
    bfloat16 on every trainer device first. Pushes now go device to device straight from the
    FSDP shards, hold one leaf's pieces at a time on the trainer devices, and run at once for
    several engines."""

    def test_push_from_fsdp_shards(self):
        if jax.device_count() != 4:
            self.skipTest("four-device test")
        devices = jax.devices()
        axes = ("tp", "fsdp", "dp")
        trainer = jax.make_mesh((1, 2, 1), axes, devices=devices[:2])
        cfg = _nine_b()
        with jax.set_mesh(trainer):
            model = text_api.init_model(cfg, jax.random.key(0), tp_size=1, fsdp_size=2, dp_size=1)[0]
        params = nnx.to_pure_dict(nnx.state(model))
        del model
        meshes = {
            "tp2": jax.make_mesh((2, 1, 1), axes, devices=devices[2:]),
            "tp1a": jax.make_mesh((1, 1, 1), axes, devices=devices[2:3]),
            "tp1b": jax.make_mesh((1, 1, 1), axes, devices=devices[3:]),
        }
        engine_cfg = EngineConfig(
            num_pages=8,
            max_context=1024,
            decode_steps=8,
            decode_buckets=(1,),
            extend_buckets=(256,),
            eos_token_ids=(0,),
            pad_id=1,
        )
        engines = {k: _engine(_engine_replica(params, cfg, m), engine_cfg) for k, m in meshes.items()}
        for engine in engines.values():
            engine.start()

        def fresh():
            """New arrays per push, as the trainer's after a step (``jax.device_put`` keeps a
            host copy of an array it moved once)."""
            with jax.set_mesh(trainer):
                return jax.block_until_ready(jax.tree.map(lambda x: x * 1.0, params))

        def push(names, version, pushed=None):
            pushed = fresh() if pushed is None else pushed
            t = time.perf_counter()
            futures = [engines[k].update_weights(pushed, version) for k in names]
            for f in futures:
                f.result()
            jax.block_until_ready([engines[k]._state for k in names])
            return time.perf_counter() - t

        push(list(engines), 1)  # compiles every engine's cuts and assemblies
        tp2 = push(["tp2"], 2)
        # The TP1 engine's device holds the inference state and, during a push, one bucket of
        # received leaves (at most push_bucket_bytes plus the largest leaf), not a second state.
        engine_device = devices[2]
        stats = engine_device.memory_stats()
        lift = stats["peak_bytes_in_use"] - stats["bytes_in_use"] + 2**30
        lift = jax.device_put(np.zeros(lift, np.uint8), engine_device)
        engine_before = engine_device.memory_stats()["bytes_in_use"]
        one = push(["tp1a"], 3)
        engine_grew = engine_device.memory_stats()["peak_bytes_in_use"] - engine_before
        del lift
        largest = max(x.nbytes for x in engines["tp1a"]._state)
        # The trainer's params exist before a push: only what the push allocates counts.
        pushed = fresh()
        # Lift what is live on the trainer devices above every earlier peak, so the push's shows.
        ballast, before = [], []
        for device in trainer.devices.flat:
            stats = device.memory_stats()
            n = stats["peak_bytes_in_use"] - stats["bytes_in_use"] + 2**30
            ballast.append(jax.device_put(np.zeros(n, np.uint8), device))
            before.append(device.memory_stats()["bytes_in_use"])
        both = push(["tp1a", "tp1b"], 4, pushed)
        grew = [
            d.memory_stats()["peak_bytes_in_use"] - b for d, b in zip(trainer.devices.flat, before)
        ]
        for engine in engines.values():
            engine.stop()
        gb = sum(x.nbytes for x in jax.tree.leaves(params)) / 1e9
        print(
            f"push of {gb:.1f} GB of float32 FSDP shards: TP2 engine {tp2:.2f} s, one TP1 engine "
            f"{one:.2f} s, two TP1 engines at once {both:.2f} s; trainer devices grew by "
            f"{max(grew) / 2**30:.2f} GiB"
        )
        abstract = engines["tp2"]._abstract
        state = jax.tree.map(lambda x: x, abstract)
        nnx.replace_by_pure_dict(state, params)
        # Bitwise against the host, for every leaf of the first four layers (both layer kinds)
        # and outside the layers, in buckets small enough that several close among them.
        checked = [
            (x, a)
            for (path, x), a in zip(
                jax.tree_util.tree_leaves_with_path(state), jax.tree.leaves(abstract)
            )
            if "layers" not in _key(path) or _key(path)[_key(path).index("layers") + 1] < 4
        ]
        with jax.set_mesh(meshes["tp2"]):
            got = _put_many(
                [x for x, _ in checked],
                [a.sharding for _, a in checked],
                [a.dtype for _, a in checked],
                64 << 20,
            )
            for (x, a), y in zip(checked, got):
                want = jax.device_put(np.asarray(x).astype(a.dtype), a.sharding)
                self.assertTrue(bool(jnp.array_equal(y, want)))
        self.assertLess(tp2, 1.0)
        # Miles' 9B row, 0.40 s: blocking per leaf (~420 leaves) alone takes ~0.3 s of it.
        self.assertLess(one, 0.4)
        self.assertLess(both, 1.5 * one)
        # One bucket per engine (at least push_bucket_bytes, at most that plus the largest leaf,
        # the 2 GB embedding, split over both trainer devices); a replicated bfloat16 model
        # would be ~9 GiB per trainer device.
        self.assertLess(max(grew), 2.5 * 2**30)
        print(f"engine device grew {engine_grew / 2**30:.2f} GiB")
        self.assertLess(engine_grew, 1.5 * (engine_cfg.push_bucket_bytes + largest))

    def test_push_while_decoding(self):
        """RL's 9B layout: FSDP shards on four devices, two TP2 engines on the other four that
        never stop decoding. A push waits for at most the one decode call in flight."""
        if jax.device_count() != 8:
            self.skipTest("eight-device test")
        devices = jax.devices()
        axes = ("tp", "fsdp", "dp")
        trainer = jax.make_mesh((1, 4, 1), axes, devices=devices[:4])
        cfg = _nine_b()
        with jax.set_mesh(trainer):
            model = text_api.init_model(cfg, jax.random.key(0), tp_size=1, fsdp_size=4, dp_size=1)[0]
        params = nnx.to_pure_dict(nnx.state(model))
        del model
        engine_cfg = EngineConfig(
            num_pages=512,
            max_context=8192,
            decode_steps=8,
            decode_buckets=(32,),
            extend_buckets=(512,),
            eos_token_ids=(0,),
            pad_id=1,
            max_group=32,
            max_sessions=32,
        )
        engines = [
            _engine(_engine_replica(params, cfg, jax.make_mesh((2, 1, 1), axes, devices=d)), engine_cfg)
            for d in (devices[4:6], devices[6:8])
        ]
        for engine in engines:
            engine.start()
        rng = np.random.default_rng(0)

        def decode(engine):  # 32 sessions decoding 4k tokens each, all the time
            return engine.generate(
                Request(rng.integers(10, 50000, 256).tolist(), _keys(rng, 32), [4096] * 32, [1.0] * 32)
            )

        results = []
        for version in (1, 2, 3):  # the first push compiles the cuts and assemblies
            busy = [decode(e) for e in engines]
            time.sleep(2.0)
            with jax.set_mesh(trainer):
                pushed = jax.block_until_ready(jax.tree.map(lambda x: x * 1.0, params))
            t = time.perf_counter()
            futures = [e.update_weights(pushed, version) for e in engines]
            done = [f.result() for f in futures]
            results.append((time.perf_counter() - t, done))
            for e, fs in zip(engines, busy):
                for f in fs:
                    e.release(f.result().session)
        for engine in engines:
            engine.stop()
        for seconds, done in results:
            print(f"push to two decoding TP2 engines: {seconds:.2f} s", done)
        seconds, done = results[-1]
        self.assertLess(seconds, 1.5)
        self.assertTrue(all(d["wait_s"] < 0.5 and d["queue_s"] < 0.5 for d in done))


@requires_real_weights
class Qwen3EngineTest(_EngineTest, absltest.TestCase):
    MODEL_ID = "Qwen/Qwen3-1.7B"
    HF_CLASS = AutoModelForCausalLM

    @staticmethod
    def load(path, tp):
        return create_qwen3_from_safetensors(path, tp_size=tp, fsdp_size=1, dp_size=1)


class Qwen3TP2EngineTest(Qwen3EngineTest):
    TP = 2


class Qwen3TP4EngineTest(Qwen3EngineTest):
    TP = 4


class Qwen3TP8EngineTest(Qwen3EngineTest):
    TP = 8


@requires_real_weights
class Qwen3_5EngineTest(_EngineTest, absltest.TestCase):
    MODEL_ID = "Qwen/Qwen3.5-0.8B"
    HF_CLASS = Qwen3_5ForConditionalGeneration
    load = staticmethod(_qwen3_5_causal_lm)


class Qwen3_5TP2EngineTest(Qwen3_5EngineTest):
    TP = 2


class Qwen3_5TP4EngineTest(Qwen3_5EngineTest):
    MODEL_ID = "Qwen/Qwen3.5-4B"  # 0.8B has 2 KV heads.
    TP = 4


if __name__ == "__main__":
    absltest.main()
