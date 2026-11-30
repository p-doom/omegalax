"""Single-controller asynchronous GRPO in one process.

The trainer owns a device sub-mesh; the remaining devices run rollout engines (TP each). An asyncio
controller keeps up to ``rollout_groups`` prompt groups in rollout (omegalax.rl.loop.LoopConfig), the
trainer thread consumes completed groups, takes one optimizer step per batch and pushes the new weights
to every engine, which apply them at their next decode-call boundary.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from absl import app, flags
import jax
from flax import nnx
import jax.numpy as jnp
import numpy as np
from transformers import AutoTokenizer

from omegalax.engine import Engine, EngineConfig, fit_num_pages
from omegalax.rl import checkpoint, loop
from omegalax.rl.envs import MathEnv, PythonToolEnv
from omegalax.rl.rollout import RolloutConfig
from omegalax.rl.trainer import TrainConfig, Trainer
from omegalax.rl.weights import WeightSync, engine_replica, load_causal_lm, sub_mesh

FLAGS = flags.FLAGS
flags.DEFINE_string("model_path", None, "HF safetensors directory.", required=True)
flags.DEFINE_string("data_path", None, "JSONL of {prompt: messages, label}.", required=True)
flags.DEFINE_string("out_dir", None, "Run directory (metrics.jsonl, config.json).", required=True)
flags.DEFINE_integer("trainer_devices", None, "Leading devices forming the trainer's mesh.", required=True)
flags.DEFINE_integer("trainer_dp", 1, "Data-parallel replicas among the trainer devices; the rest is FSDP.")
flags.DEFINE_integer("engine_devices", None, "Following devices, split into engines of engine_tp each.", required=True)
flags.DEFINE_integer("engine_tp", 1, "Tensor-parallel devices per engine.")
flags.DEFINE_integer("num_steps", None, "Optimizer steps.", required=True)
flags.DEFINE_integer("groups_per_step", 32, "Prompt groups per optimizer step.")
flags.DEFINE_integer("group_size", 8, "Samples per prompt.")
flags.DEFINE_integer("max_response", 8192, "Tokens after the prompt (generated and observed).")
flags.DEFINE_float("temperature", 1.0, "Sampling temperature (no top-p/top-k).")
flags.DEFINE_integer("rollout_groups", 64, "Groups in rollout (generating or in a tool call) across all engines.")
flags.DEFINE_integer("max_staleness", 4, "No trained token older than this many versions; 0: synchronous launch-order batches.")
flags.DEFINE_integer("max_untrained", 160, "Launch while fewer groups are untrained; in [groups_per_step, (max_staleness + 1) * groups_per_step].")
flags.DEFINE_float("lr", 1e-6, "Constant learning rate.")
flags.DEFINE_float("weight_decay", 0.1, "AdamW weight decay (matrices only).")
flags.DEFINE_float("adam_b1", 0.9, "Adam beta1.")
flags.DEFINE_float("adam_b2", 0.98, "Adam beta2.")
flags.DEFINE_float("adam_eps", 1e-8, "Adam epsilon.")
flags.DEFINE_float("max_grad_norm", 1.0, "Global gradient-norm clip.")
flags.DEFINE_float("eps_low", 0.2, "PPO clip below 1.")
flags.DEFINE_float("eps_high", 0.28, "PPO clip above 1.")
flags.DEFINE_integer("tokens_per_microbatch", 32768, "Tokens per trainer microbatch (rows x row_tokens).")
flags.DEFINE_integer("row_tokens", 8192, "Trainer row length; samples are packed into rows.")
flags.DEFINE_integer("logit_tile_tokens", 4096, "Positions per float32 logits tile in the trainer.")
flags.DEFINE_bool("host_optimizer", False, "Keep the float32 master and Adam state in host memory (large models).")
flags.DEFINE_float("kv_margin_gb", 1.0, "Device memory each engine leaves free beside its fitted KV pool (fit_num_pages).")
flags.DEFINE_integer("max_sessions", 256, "Concurrent sessions per engine.")
flags.DEFINE_integer("decode_steps", 8, "Decode steps per engine device call.")
flags.DEFINE_list(
    "decode_buckets", [],
    "Engine decode batch buckets (default: 16, every 32 rows, --max_sessions). Coarse buckets pad: "
    "16,32,64,128,264 left 36 % of decode row-steps empty at 264 sessions.",
)
flags.DEFINE_list("extend_buckets", ["512", "1024", "2048", "4096", "8192"], "Engine extend token buckets.")
flags.DEFINE_enum("env", "math", ["math", "python_tool"], "Single-turn math, or math with a Python tool.")
flags.DEFINE_bool("thinking", None, "Thinking mode (deepscaler grading) or not (last \\boxed).", required=True)
flags.DEFINE_integer("max_turns", 16, "python_tool: policy turns per episode.")
flags.DEFINE_float("tool_timeout_s", 30.0, "python_tool: execution timeout (reported to the policy).")
flags.DEFINE_integer("tool_memory_gb", 4, "python_tool: address-space limit per execution.")
flags.DEFINE_integer("tool_output_chars", 4000, "python_tool: output kept per execution.")
flags.DEFINE_integer("max_tool_procs", 64, "python_tool: concurrent executions.")
flags.DEFINE_integer("grade_workers", 16, "Reward grading processes.")
flags.DEFINE_float("grade_timeout_s", 30.0, "Grading timeout; a timed-out sample is missing.")
flags.DEFINE_integer("seed", 0, "Seed for prompt order and sampling keys.")
flags.DEFINE_string("eval_path", None, "JSONL evaluated with one sample per row.", required=True)
flags.DEFINE_integer("eval_every", 10, "Steps between evaluations (also one before step 1).")
flags.DEFINE_integer("eval_samples", 1, "Samples per evaluation task.")
flags.DEFINE_integer("eval_concurrency", 64, "Evaluation samples in flight.")
flags.DEFINE_integer("dump_every", 50, "Steps between dumps of the trained samples (samples/step_*.jsonl).")
flags.DEFINE_integer("save_every", 0, "Steps between policy snapshots in inference dtypes (checkpoints/step_*.npz; 0: never).")
flags.DEFINE_integer("ckpt_every", 0, "Steps between resumable checkpoints (state/: master, optimizer, loop; 0: never).")
flags.DEFINE_bool("resume", False, "Continue from the latest checkpoint in out_dir/state (it must exist).")


def main(argv):
    del argv
    out = Path(FLAGS.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(FLAGS.flag_values_dict(), indent=1, default=str))
    compiles = [0]

    def count_compile(event, duration_s, **kwargs):
        if event == "/jax/core/compile/backend_compile_duration":
            compiles[0] += 1

    jax.monitoring.register_event_duration_secs_listener(count_compile)
    devices = jax.devices()
    nt, tp = FLAGS.trainer_devices, FLAGS.engine_tp
    if nt + FLAGS.engine_devices > len(devices) or FLAGS.engine_devices % tp:
        raise ValueError(f"{nt} trainer + {FLAGS.engine_devices} engine devices (tp={tp}) on {len(devices)} visible.")
    ne = FLAGS.engine_devices // tp
    per_engine = -(-FLAGS.rollout_groups // ne) * FLAGS.group_size + -(-FLAGS.eval_concurrency // ne)
    if FLAGS.rollout_groups > FLAGS.max_untrained:
        raise ValueError("rollout_groups cannot exceed max_untrained.")
    if FLAGS.eval_samples > FLAGS.group_size:
        raise ValueError("eval_samples must not exceed group_size (the engine's max_group).")
    if FLAGS.eval_concurrency < FLAGS.eval_samples * ne:
        raise ValueError("eval_concurrency must allow one evaluation group per engine.")
    if per_engine > FLAGS.max_sessions:
        raise ValueError(f"Up to {per_engine} sessions per engine exceed max_sessions={FLAGS.max_sessions}.")
    tokenizer = AutoTokenizer.from_pretrained(FLAGS.model_path)
    eos = (tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    pad = eos[1]
    grader = ProcessPoolExecutor(FLAGS.grade_workers, mp_context=multiprocessing.get_context("forkserver"))
    if FLAGS.env == "math":
        env = MathEnv(tokenizer, grader, FLAGS.grade_timeout_s, thinking=FLAGS.thinking)
    else:
        env = PythonToolEnv(
            tokenizer, grader, FLAGS.grade_timeout_s, thinking=FLAGS.thinking, max_turns=FLAGS.max_turns,
            tool_timeout_s=FLAGS.tool_timeout_s, tool_memory_bytes=FLAGS.tool_memory_gb << 30,
            tool_output_chars=FLAGS.tool_output_chars, max_tool_procs=FLAGS.max_tool_procs,
        )
    eval_tasks = [json.loads(line) for line in open(FLAGS.eval_path)]
    rows = [json.loads(line) for line in open(FLAGS.data_path)] + eval_tasks
    max_context = max(len(env.prompt(r)) for r in rows) + FLAGS.max_response
    if max_context > FLAGS.row_tokens:
        raise ValueError(f"Longest prompt + max_response = {max_context} exceeds row_tokens={FLAGS.row_tokens}.")

    t0 = time.perf_counter()
    if nt % FLAGS.trainer_dp:
        raise ValueError(f"trainer_dp={FLAGS.trainer_dp} does not divide trainer_devices={nt}.")
    model, cfg = load_causal_lm(FLAGS.model_path, sub_mesh(devices[:nt], 1, nt // FLAGS.trainer_dp, FLAGS.trainer_dp))
    trainer = Trainer(
        model,
        cfg,
        TrainConfig(
            lr=FLAGS.lr, weight_decay=FLAGS.weight_decay, adam_b1=FLAGS.adam_b1,
            adam_b2=FLAGS.adam_b2, adam_eps=FLAGS.adam_eps, max_grad_norm=FLAGS.max_grad_norm,
            eps_low=FLAGS.eps_low, eps_high=FLAGS.eps_high,
            tokens_per_microbatch=FLAGS.tokens_per_microbatch,
            row_tokens=FLAGS.row_tokens,
            logit_tile_tokens=FLAGS.logit_tile_tokens, pad_id=pad,
            host_optimizer=FLAGS.host_optimizer,
            temperature=FLAGS.temperature,
        ),
    )
    del model
    ckpt = checkpoint.manager(out / "state")
    start = checkpoint.restore(ckpt, trainer) if FLAGS.resume else loop.FRESH
    ecfg = EngineConfig(
        num_pages=0,  # each engine's pool is fitted to its devices below
        max_context=max_context,
        decode_steps=FLAGS.decode_steps,
        decode_buckets=tuple(int(x) for x in FLAGS.decode_buckets)
        or tuple(sorted({16, *range(32, FLAGS.max_sessions, 32), FLAGS.max_sessions})),
        extend_buckets=tuple(int(x) for x in FLAGS.extend_buckets),
        eos_token_ids=eos,
        pad_id=pad,
        max_group=FLAGS.group_size,
        max_sessions=FLAGS.max_sessions,
    )
    sync = WeightSync(trainer.graphdef, trainer.params)
    params = nnx.to_pure_dict(trainer.params)
    num_pages = []
    for i in range(ne):
        mesh = sub_mesh(devices[nt + i * tp : nt + (i + 1) * tp], tp, 1, 1)
        replica = engine_replica(params, cfg, mesh)
        # The engine sizes its own pool (one source of truth); every session may hold max_context tokens of
        # KV pages at once.
        pages = fit_num_pages(replica, ecfg, margin_bytes=int(FLAGS.kv_margin_gb * 2**30))
        if per_engine * -(-max_context // EngineConfig.page_size) > pages:
            raise ValueError(f"{per_engine} sessions of up to {max_context} tokens per engine need more than the "
                             f"{pages} KV pages that fit engine {i}.")
        num_pages.append(pages)
        sync.add(Engine(replica, dataclasses.replace(ecfg, num_pages=pages)))
        del replica
    del params
    engines = sync.engines
    t1 = time.perf_counter()
    with ThreadPoolExecutor(len(engines)) as pool:
        warm = list(pool.map(lambda e: e.start(), engines))
    # Engines start at version 0; this gives them the trainer's (a resumed run's) and compiles their update.
    sync.push(trainer.params, trainer.version)
    print(json.dumps({"time": time.time(), "load_s": t1 - t0, "engine_warmup_s": time.perf_counter() - t1,
                      "warmup_buckets_s": warm[0], "version": trainer.version, "num_pages": num_pages,
                      "mem/limit_gb": [round(d.memory_stats()["bytes_limit"] / 2**30, 1) for d in devices]}), flush=True)

    metrics_file = open(out / "metrics.jsonl", "a")

    (out / "samples").mkdir(exist_ok=True)

    def dump(step, samples):
        with open(out / "samples" / f"step_{step:06d}.jsonl", "w") as f:
            for s in samples:
                f.write(json.dumps(dataclasses.asdict(s)) + "\n")

    (out / "checkpoints").mkdir(exist_ok=True)
    writer = ThreadPoolExecutor(1)

    def save(step, params):
        # bfloat16 has no numpy dtype: stored as its uint16 bits under a "|bfloat16" key.
        arrays = {}
        for path, x in jax.tree_util.tree_flatten_with_path(jax.device_get(params))[0]:
            key = jax.tree_util.keystr(path)
            arrays[key + "|bfloat16" if x.dtype == jnp.bfloat16 else key] = x.view(np.uint16) if x.dtype == jnp.bfloat16 else x
        writer.submit(np.savez, out / "checkpoints" / f"step_{step:06d}.npz", **arrays)

    def log(m):
        if "step" in m:
            stats = [d.memory_stats() for d in devices]
            m["mem/peak_gb"] = [round(x["peak_bytes_in_use"] / 2**30, 1) for x in stats]
            m["mem/in_use_gb"] = [round(x["bytes_in_use"] / 2**30, 1) for x in stats]
            m["mem/host_rss_gb"] = round(int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30, 1)
            # Executables built (compiled or loaded from the persistent cache) since the last step.
            m["jit/compiles"] = compiles[0]
            compiles[0] = 0
        line = json.dumps({"time": time.time(), **m})
        print(line, flush=True)
        metrics_file.write(line + "\n")
        metrics_file.flush()

    lcfg = loop.LoopConfig(
        num_steps=FLAGS.num_steps,
        groups_per_step=FLAGS.groups_per_step,
        rollout_groups=FLAGS.rollout_groups,
        max_staleness=FLAGS.max_staleness,
        max_untrained=FLAGS.max_untrained,
        rollout=RolloutConfig(FLAGS.group_size, FLAGS.max_response, FLAGS.temperature),
        seed=FLAGS.seed,
        eval_every=FLAGS.eval_every,
        eval_samples=FLAGS.eval_samples,
        eval_concurrency=FLAGS.eval_concurrency,
        dump_every=FLAGS.dump_every,
        save_every=FLAGS.save_every,
        ckpt_every=FLAGS.ckpt_every,
    )
    tasks = loop.jsonl_tasks(FLAGS.data_path, FLAGS.seed)
    try:
        asyncio.run(loop.run(trainer, engines, sync, env, tasks, eval_tasks, lcfg, log, dump, save,
                             lambda state: checkpoint.save(ckpt, trainer, state), start))
    finally:
        ckpt.wait_until_finished()
        ckpt.close()
        writer.shutdown()
        for e in engines:
            e.stop()
        grader.shutdown(cancel_futures=True)


if __name__ == "__main__":
    app.run(main)
