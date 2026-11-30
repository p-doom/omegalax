"""Token-in/token-out rollout engine over a paged KV cache.

A session is one sequence resident in the cache across turns. A turn appends
tokens (a prompt, or ``[last sampled token] + tool output``), runs one packed
extend that samples the turn's first token, then decodes ``decode_steps`` tokens
per device call until ``max_new_tokens`` or EOS. All device work runs on one
engine thread; public methods enqueue commands and return futures.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import itertools
import queue
import threading
import time
from concurrent.futures import Future
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from omegalax.engine import steps
from omegalax.models.kv_cache import EXTEND_TILE
from omegalax.models.qwen3_5.cache import LinearExtend
from omegalax.models.qwen3_5.deltanet import CHUNK_SIZE as _DELTANET_CHUNK
from omegalax.models.qwen3_5.deltanet import GatedDeltaNet


@dataclasses.dataclass(frozen=True)
class EngineConfig:
    num_pages: int
    max_context: int
    decode_steps: int
    decode_buckets: tuple[int, ...]
    extend_buckets: tuple[int, ...]
    eos_token_ids: tuple[int, ...]
    pad_id: int
    max_group: int = 16
    max_sessions: int = 256
    page_size: int = 64
    extend_rows: int = 128
    spare_work: int = 132
    # Bytes (in the engine's dtypes) a weight push moves between blocks; one bucket's pieces are
    # what a push holds on the trainer's devices. 0 blocks after every leaf.
    push_bucket_bytes: int = 512 << 20


@dataclasses.dataclass(frozen=True)
class Request:
    """Starts one session per key from ``tokens`` (``session is None``) or continues ``session``.

    ``keys`` is uint32 threefry key data shaped ``(n, 2)``; the token at position ``p`` of a
    session is sampled with ``fold_in(key, p)``, so sampling does not depend on batching or
    eviction. ``max_new_tokens`` and ``temperatures`` hold one entry per key.
    """

    tokens: Sequence[int]
    keys: np.ndarray
    max_new_tokens: Sequence[int]
    temperatures: Sequence[float]
    session: int | None = None
    stop_at_eos: bool = True


@dataclasses.dataclass(frozen=True)
class Completion:
    session: int
    tokens: list[int]
    logprobs: list[float]
    weight_versions: list[int]
    finish_reason: str


@dataclasses.dataclass(eq=False)
class _Turn:
    future: Future
    remaining: int
    temperature: float
    key_data: np.ndarray
    stop_at_eos: bool
    tokens: list[int] = dataclasses.field(default_factory=list)
    logprobs: list[float] = dataclasses.field(default_factory=list)
    versions: list[int] = dataclasses.field(default_factory=list)
    # Decode calls with this turn dispatched but not yet processed; while any is, the device
    # carry holds the turn's latest token, position and remaining count.
    inflight: int = 0


@dataclasses.dataclass(eq=False)
class _DecodeCall:
    """A dispatched decode call: its rows' turns, device outputs and weights version."""

    rows: list[tuple["_Session", _Turn]]
    out: list[jax.Array]
    version: int


@dataclasses.dataclass(eq=False)
class _Session:
    id: int
    tokens: list[int]
    page_row: np.ndarray
    slot: int
    pages: list[int] = dataclasses.field(default_factory=list)
    length: int = 0
    turn: _Turn | None = None
    forks: list["_Session"] = dataclasses.field(default_factory=list)
    last_used: float = 0.0
    # Admitted to the current turn: its pages are never evicted and the pages it may still
    # allocate before the turn ends are reserved.
    admitted: bool = False


class OutOfPages(Exception):
    pass


def _qkv_shard_order(d: GatedDeltaNet, tp: int) -> np.ndarray:
    """``d``'s ``[q | k | v]`` channels regrouped per tensor-parallel shard: ``[q_r | k_r | v_r]``."""
    q_TP = np.arange(d.key_dim).reshape(tp, -1)
    v_TO = np.arange(d.value_dim).reshape(tp, -1)
    return np.concatenate([q_TP, d.key_dim + q_TP, 2 * d.key_dim + v_TO], axis=1).reshape(-1)


def _inference_layout(model: nnx.Module, state: nnx.State, tp: int) -> list:
    """Per state leaf, ``(dtype, axis, order)``: how the engine stores it.

    Every Linear kernel and embedding table is stored in its module's compute dtype, which the
    forward pass casts it to before every use anyway, except the output projection (the lm_head,
    or a tied embedding): it keeps its storage dtype because the trainer's loss multiplies it
    directly. A tied table's lookup casts the gathered rows, so it equals a compute-dtype
    table's lookup bit for bit. A DeltaNet layer's
    ``in_proj_qkv`` kernel (columns) and ``conv_weight`` (rows) are reordered to
    ``_qkv_shard_order`` along ``axis``, the layout ``GatedDeltaNet._cached`` expects.
    """
    dtypes, orders = {}, {}
    for path, m in nnx.iter_modules(model):
        if isinstance(m, nnx.Linear) and m is not model.lm_head:
            dtypes[(*path, "kernel")] = m.dtype
        elif isinstance(m, nnx.Embed) and model.lm_head is not None:
            dtypes[(*path, "embedding")] = m.dtype
        elif isinstance(m, GatedDeltaNet):
            order = _qkv_shard_order(m, tp)
            orders[(*path, "in_proj_qkv", "kernel")] = (1, order)
            orders[(*path, "conv_weight")] = (0, order)
    layout = []
    for path, x in jax.tree_util.tree_leaves_with_path(state):
        key = _key(path)
        layout.append((dtypes.get(key, x.dtype), *orders.get(key, (None, None))))
    return layout


def _reorder(x: jax.Array, axis: int, order: np.ndarray) -> jax.Array:
    return x.at[(slice(None),) * axis + (order,)].get(out_sharding=jax.typeof(x).sharding.spec)


def _key(path) -> tuple:
    """A state leaf's path as dict keys; the same for a model State and its pure dict."""
    return tuple(k.key for k in path if isinstance(k, jax.tree_util.DictKey))


def _crosses(x, sharding: NamedSharding) -> bool:
    """Whether ``x`` reaches ``sharding`` device to device from other devices (``_put``)."""
    return isinstance(x, jax.Array) and x.sharding.device_set != sharding.device_set


def _put(x, sharding: NamedSharding, dtype) -> jax.Array:
    """One leaf through ``_put_many``."""
    return _put_many([x], [sharding], [dtype], 0)[0]


def _put_many(xs: list, shardings: list, dtypes: list, bucket_bytes: int) -> list[jax.Array]:
    """All of ``_put_buckets`` as one list."""
    out = [None] * len(xs)
    for leaves, placed in _put_buckets(xs, shardings, dtypes, bucket_bytes):
        for i, y in zip(leaves, placed):
            out[i] = y
    return out


def _put_buckets(xs: list, shardings: list, dtypes: list, bucket_bytes: int):
    """Yields ``(indices, arrays)``: ``xs`` as ``dtypes`` on ``shardings``, device to device.
    ``jax.device_put`` goes through the host when no shard of an array has a target shard's
    exact index, e.g. FSDP-sharded or replicated trainer arrays onto TP-sharded engine leaves
    on other devices. Here each target shard is assembled from pieces: the overlap of every
    source shard holding part of it, cut and cast on that shard's device and copied to the
    target device. Where several source shards hold the same part (replicas), the one at the
    target device's id modulo their count serves it, so pushes to several engines spread over
    the source devices.

    Leaves go in buckets of at least ``bucket_bytes`` (in the target dtype): per bucket one
    cut-and-cast program per source device, one batched copy per target device and one assembly
    program per target device, so dispatch costs per bucket, not per piece. Each bucket
    completes before it is yielded, so the source devices hold at most one bucket's pieces.
    Leaves on the target's devices already, or on the host, come one at a time."""
    bucket, size = [], 0
    for i, (x, sharding, dtype) in enumerate(zip(xs, shardings, dtypes)):
        if not isinstance(x, jax.Array):
            yield [i], [jax.device_put(np.asarray(x, dtype), sharding)]
        elif x.sharding.device_set == sharding.device_set:
            with jax.set_mesh(x.sharding.mesh):
                y = jax.device_put(x.astype(dtype), sharding)
            yield [i], [y]
        else:
            bucket.append(i)
            size += x.size * jnp.dtype(dtype).itemsize
            if size >= bucket_bytes:
                yield bucket, _put_bucket(bucket, xs, shardings, dtypes)
                bucket, size = [], 0
    if bucket:
        yield bucket, _put_bucket(bucket, xs, shardings, dtypes)


def _put_bucket(leaves: list[int], xs, shardings, dtypes) -> list[jax.Array]:
    cuts = collections.defaultdict(list)  # source device -> (array, cut, dtype, piece key)
    plan = {}  # (leaf, target device) -> (shard shape, [(piece key, offset)])
    pieces = {}
    for i in leaves:
        x, dtype = xs[i], jnp.dtype(dtypes[i])
        for device, index in shardings[i].addressable_devices_indices_map(x.shape).items():
            want = tuple(r.indices(n)[:2] for r, n in zip(index, x.shape))
            parts = {}  # overlap with the target shard -> source shards holding it
            for s in x.addressable_shards:
                have = tuple(r.indices(n)[:2] for r, n in zip(s.index, x.shape))
                part = tuple((max(h0, w0), min(h1, w1)) for (h0, h1), (w0, w1) in zip(have, want))
                if all(a < b for a, b in part):
                    parts.setdefault(part, []).append((s, have))
            entries = []
            for part, holders in parts.items():
                s, have = holders[device.id % len(holders)]
                cut = tuple((a - h0, b - h0) for (a, b), (h0, _) in zip(part, have))
                key = (i, device.id, part)
                if s.data.dtype == dtype and all((a, b) == (0, n) for (a, b), n in zip(cut, s.data.shape)):
                    pieces[key] = s.data
                else:
                    cuts[s.device].append((s.data, cut, dtype, key))
                entries.append((key, tuple(a - w0 for (a, _), (w0, _) in zip(part, want))))
            plan[(i, device)] = (tuple(b - a for a, b in want), entries)
    for device, items in cuts.items():
        # A one-device array may only be computed on under no mesh or a mesh of its device.
        with jax.set_mesh(jax.sharding.Mesh(np.array([device]), ("d",))):
            cut = _cut_many(tuple(a for a, *_ in items), tuple((c, d) for _, c, d, _ in items))
        pieces.update(zip((k for *_, k in items), cut))
    targets = collections.defaultdict(list)
    for (i, device), (_, entries) in plan.items():
        targets[device] += [k for k, _ in entries]
    for device, keys in targets.items():
        pieces.update(zip(keys, jax.device_put([pieces[k] for k in keys], device)))
    shards = {}
    for device in targets:
        tiled = [(i, shape, e) for (i, d), (shape, e) in plan.items() if d == device]
        whole = [t for t in tiled if len(t[2]) == 1 and pieces[t[2][0][0]].shape == t[1]]
        for i, _, e in whole:
            shards[(i, device)] = pieces[e[0][0]]
        tiled = [t for t in tiled if t not in whole]
        if tiled:
            with jax.set_mesh(jax.sharding.Mesh(np.array([device]), ("d",))):
                built = _assemble_many(
                    tuple(tuple(pieces[k] for k, _ in e) for _, _, e in tiled),
                    tuple(shape for _, shape, _ in tiled),
                    tuple(tuple(o for _, o in e) for _, _, e in tiled),
                )
            shards.update(zip(((i, device) for i, _, _ in tiled), built))
    out = []
    for i in leaves:
        devices = shardings[i].addressable_devices_indices_map(xs[i].shape)
        out.append(
            jax.make_array_from_single_device_arrays(
                xs[i].shape, shardings[i], [shards[(i, d)] for d in devices]
            )
        )
    return jax.block_until_ready(out)


@functools.partial(jax.jit, static_argnums=(1,))
def _cut_many(xs, cuts):
    """Each ``x[cut]`` (pairs of start, stop) as its dtype."""
    return tuple(
        x[tuple(slice(a, b) for a, b in cut)].astype(dtype) for x, (cut, dtype) in zip(xs, cuts)
    )


@functools.partial(jax.jit, static_argnums=(1, 2))
def _assemble_many(pieces, shapes, offsets):
    """For each shard, one array of its shape from its pieces placed at its offsets."""
    out = []
    for ps, shape, offs in zip(pieces, shapes, offsets):
        shard = jnp.zeros(shape, ps[0].dtype)
        for piece, offset in zip(ps, offs):
            shard = jax.lax.dynamic_update_slice(shard, piece, offset)
        out.append(shard)
    return tuple(out)


def _layers(model: nnx.Module):
    return model.text.layers if isinstance(model, steps.Qwen3_5ForCausalLM) else model.layers


def _pool_specs(model: nnx.Module, cfg: EngineConfig, tp: int) -> list:
    """Per layer, ``(shape, dtype, spec)`` of its pools: two KV page pools, or a DeltaNet conv
    window and state per session slot. Pools are sharded like the activations they hold: KV and
    DeltaNet states by head, the conv window by channel (the sharding of in_proj_qkv's output)."""
    num_slots = cfg.max_sessions + 2
    specs = []
    for layer in _layers(model):
        if hasattr(layer, "attn"):
            a = layer.attn
            if a.num_kv_heads % tp:
                raise ValueError(f"{a.num_kv_heads} KV heads do not split over tp={tp}.")
            shape = (a.num_kv_heads, cfg.num_pages, cfg.page_size, a.head_dim)
            page = (shape, jnp.bfloat16, P("tp"))
            specs.append((page, page))
        else:
            d = layer.linear_attn
            if d.num_k_heads % tp:
                raise ValueError(f"{d.num_k_heads} DeltaNet key heads do not split over tp={tp}.")
            conv_shape = (num_slots, d.conv_kernel_size - 1, 2 * d.key_dim + d.value_dim)
            state_shape = (num_slots, d.num_v_heads, d.head_k_dim, d.head_v_dim)
            specs.append(
                (
                    (conv_shape, jnp.bfloat16, P(None, None, "tp")),
                    (state_shape, jnp.float32, P(None, "tp")),
                )
            )
    return specs


def fit_num_pages(model: nnx.Module, cfg: EngineConfig, margin_bytes: int = 1 << 30) -> int:
    """KV pages that fill the memory free on the model's devices after its weights, less what
    serving needs beside the pool: a push's staging (one bucket plus the largest leaf), the temp
    buffers of the largest decode and extend programs, the DeltaNet session slots and
    ``margin_bytes``. Raises unless one ``max_context`` session fits. ``cfg.num_pages`` is
    ignored."""
    leaves = jax.tree.leaves(nnx.state(model))
    mesh = leaves[0].sharding.mesh
    tp = mesh.shape["tp"]
    stats = [d.memory_stats() for d in mesh.devices.flat]
    if any(s is None for s in stats):
        raise ValueError(f"No memory statistics on {mesh.devices.flat[0].platform}.")
    free = min(s["bytes_limit"] - s["bytes_in_use"] for s in stats)
    largest = max(shard.data.nbytes for x in leaves for shard in x.addressable_shards)
    temp = lambda n: Engine(model, dataclasses.replace(cfg, num_pages=n))._program_temp_bytes()

    def per_device(num_pages):
        specs = _pool_specs(model, dataclasses.replace(cfg, num_pages=num_pages), tp)
        return sum(np.prod(sh) * jnp.dtype(dt).itemsize for x in specs for sh, dt, _ in x) // tp

    page = per_device(2) - per_device(1)
    need = -(-cfg.max_context // cfg.page_size)

    def fit(num_pages):
        t = temp(num_pages)
        pages = int((free - cfg.push_bucket_bytes - largest - t - margin_bytes - (per_device(1) - page)) // page)
        if pages < need:
            raise ValueError(
                f"{free / 2**30:.1f} GiB free, less {t / 2**30:.1f} GiB of program temps, a push's "
                f"staging and the margin, holds {pages} KV pages; one session of "
                f"max_context={cfg.max_context} needs {need}."
            )
        return pages

    # The programs' temps grow a little with the pool before they level off: size the pool on a
    # tiny pool's temps, then again on the temps at that size. Temps do not shrink as the pool
    # grows, so the second, smaller pool fits.
    return fit(fit(2))


class Engine:
    def __init__(self, model: nnx.Module, cfg: EngineConfig):
        self.cfg = cfg
        S = cfg.page_size
        self._max_pages = -(-cfg.max_context // S)
        graphdef, state = nnx.split(model)
        self._mesh = jax.tree.leaves(state)[0].sharding.mesh
        tp = self._mesh.shape["tp"]
        if self._mesh.shape["fsdp"] != 1 or self._mesh.shape["dp"] != 1:
            raise ValueError(
                f"The engine shards over 'tp' only; got mesh {dict(self._mesh.shape)}."
            )
        # The jitted programs take the state as a flat leaf list so their cache keys depend on
        # array types only, not on nnx variable metadata.
        self._abstract = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), state
        )
        layout = _inference_layout(model, state, tp)
        # Each leaf's cast (and channel regroup) is an ahead-of-time executable, one per distinct
        # leaf type, so a push of any subset of leaves (e.g. LoRA adapters) compiles nothing. The
        # engine traces under its own mesh, whatever mesh the caller has set, if any.
        paths = jax.tree_util.tree_flatten_with_path(self._abstract)[0]
        self._index = {_key(path): i for i, (path, _) in enumerate(paths)}
        executables = {}
        self._to_inference, self._write = [], []
        with jax.set_mesh(self._mesh):
            for (_, a), (d, axis, order) in zip(paths, layout):
                sig = (a.shape, a.dtype, a.sharding, d, axis, None if order is None else bytes(order))
                if sig not in executables:
                    if order is None:
                        cast = lambda x, d=d: x.astype(d)
                    else:
                        cast = lambda x, d=d, axis=axis, order=order: _reorder(x.astype(d), axis, order)
                    to_inference = jax.jit(cast).lower(a).compile()
                    # A push writes the cast leaf into the old one's buffer (donated), in place.
                    # keep_unused: jit prunes the unused `old`, which would then be neither donated
                    # nor aliased, and every push would allocate a second copy of the weights.
                    write = jax.jit(
                        lambda old, x, cast=cast: cast(x), donate_argnums=0, keep_unused=True
                    )
                    executables[sig] = to_inference, write.lower(to_inference.out_info, a).compile()
                self._to_inference.append(executables[sig][0])
                self._write.append(executables[sig][1])
        # Score runs the trainer forward, which needs the trainer's channel order back.
        # The closure must not capture self: the cycle would keep a dropped Engine, and the state it
        # holds, alive until the cyclic GC runs (fit_num_pages' throwaway Engines then pinned a
        # second copy of the state through warmup and OOMed a fitted pool).
        reordered = self._reordered = [i for i, (_, _, order) in enumerate(layout) if order is not None]
        self._to_trainer_order = jax.jit(
            lambda leaves: [
                _reorder(x, layout[i][1], np.argsort(layout[i][2])) for i, x in zip(reordered, leaves)
            ]
        )
        self._state = jax.tree.leaves(state)
        graphdef = (graphdef, jax.tree.structure(state))
        layers = _layers(model)
        num_slots = cfg.max_sessions + 2
        self._pool_specs = _pool_specs(model, cfg, tp)
        self._linear = any(not hasattr(x, "attn") for x in layers)
        if self._linear:
            linear = next(x.linear_attn for x in layers if not hasattr(x, "attn"))
            self._conv_k = linear.conv_kernel_size
        self._block_q = EXTEND_TILE
        self._align = max(self._block_q, _DELTANET_CHUNK if self._linear else 1)
        self._free_slots = list(range(num_slots - 1, steps.TRASH_SLOT, -1))
        self._carry_shape = (num_slots, 3)
        self._pools = None
        bind = lambda fn: lambda *args, **kwargs: fn(graphdef, *args, **kwargs)
        # XLA's dot merger would concatenate the weights of sibling projections (DeltaNet's four
        # in_proj) on every call, a full extra weight copy per decode step.
        no_merge = {"xla_gpu_dot_merger_threshold_mb": 0}
        self._decode_jit = jax.jit(
            bind(steps.decode),
            static_argnames=("num_steps", "num_work"),
            donate_argnums=(1, 2),
            compiler_options=no_merge,
        )
        self._extend_jit = jax.jit(
            bind(steps.extend),
            static_argnames=("block_q",),
            donate_argnums=(1,),
            compiler_options=no_merge,
        )
        self._score = jax.jit(bind(steps.score), static_argnames=("pad_id",))
        self._eos = np.asarray(cfg.eos_token_ids, np.int32)
        self._free = list(range(cfg.num_pages - 1, 0, -1))
        self._refs = np.zeros(cfg.num_pages, np.int32)
        self._sessions: dict[int, _Session] = {}
        self._ids = itertools.count()
        self._extend_queue: collections.deque[_Session] = collections.deque()
        self._decoding: dict[int, _Session] = {}
        self._inflight: collections.deque[_DecodeCall] = collections.deque()
        self._version = 0
        self._commands: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._error: BaseException | None = None
        self._command: tuple = ()
        self._thread: threading.Thread | None = None
        # Cumulative counters, read from any thread: extend_s / decode_s (seconds in device
        # calls), extend_calls, extend_tokens, decode_calls, decode_tokens, decode_row_steps
        # (bucket rows x steps), decode_rows (turns' rows in the calls), decode_masked_rows (rows
        # of turns that had ended before their call was processed), evict_idle / evict_waiting
        # (evictions by victim kind) and evicted_tokens. Decode row-steps split exactly into
        # tokens, bucket padding (row_steps - steps x rows), masked rows (steps x masked_rows)
        # and the steps after a turn ends within its last call (the rest).
        self.stats = collections.Counter()

    def start(self) -> dict[str, float]:
        """Starts the engine thread and returns once it is ready to serve.

        The thread casts the weights, allocates the page pool and compiles every bucket ahead of
        time, running it once on inactive rows; it returns the seconds each bucket took. All
        device work stays on this thread because JAX's trace and compile caches are thread-local.
        The pool is allocated here, not in ``__init__``, so a caller can drop its float32 model
        first.
        """
        ready = Future()
        self._thread = threading.Thread(target=self._loop, args=(ready,), daemon=True)
        self._thread.start()
        return ready.result()

    def _program_temp_bytes(self) -> int:
        """Temp buffers of the largest decode and extend programs, compiled from abstract values;
        they do not depend on the pool's size."""
        abstract = lambda shape, dtype, spec: jax.ShapeDtypeStruct(
            shape, dtype, sharding=NamedSharding(self._mesh, spec)
        )
        pools = [tuple(abstract(*spec) for spec in specs) for specs in self._pool_specs]
        state = [cast.out_info for cast in self._to_inference]
        carry = abstract(self._carry_shape, jnp.int32, P())
        B, T = max(self.cfg.decode_buckets), max(self.cfg.extend_buckets)
        with jax.set_mesh(self._mesh):
            decode = self._decode_jit.lower(
                state,
                pools,
                carry,
                *self._decode_inputs([], B),
                self._eos,
                num_steps=self.cfg.decode_steps,
                num_work=B + self.cfg.spare_work,
            ).compile()
            extend = self._extend_jit.lower(
                state, pools, *self._extend_inputs([], T), block_q=self._block_q
            ).compile()
        return max(c.memory_analysis().temp_size_in_bytes for c in (decode, extend))

    def _warmup(self) -> dict[str, float]:
        self._state = [cast(x) for cast, x in zip(self._to_inference, self._state)]
        zeros = lambda shape, dtype, spec: jax.jit(
            lambda: jnp.zeros(shape, dtype), out_shardings=NamedSharding(self._mesh, spec)
        )()
        self._pools = [tuple(zeros(*spec) for spec in specs) for specs in self._pool_specs]
        self._carry = zeros(self._carry_shape, jnp.int32, P())
        # Ahead-of-time executables: a jitted call would recompile whenever JAX's jit cache key
        # changes, as it does on each thread's first tokamax op (jax.make_user_context).
        self._decode, self._extend, seconds = {}, {}, {}
        for B in self.cfg.decode_buckets:
            t = time.perf_counter()
            inputs = self._decode_inputs([], B)
            self._decode[B] = self._decode_jit.lower(
                self._state,
                self._pools,
                self._carry,
                *inputs,
                self._eos,
                num_steps=self.cfg.decode_steps,
                num_work=B + self.cfg.spare_work,
            ).compile()
            jax.block_until_ready(self._decode_call(inputs))
            seconds[f"decode_{B}"] = time.perf_counter() - t
        for T in self.cfg.extend_buckets:
            t = time.perf_counter()
            inputs = self._extend_inputs([], T)
            self._extend[T] = self._extend_jit.lower(
                self._state, self._pools, *inputs, block_q=self._block_q
            ).compile()
            self._run_extend_call(inputs)
            seconds[f"extend_{T}"] = time.perf_counter() - t
        self.stats.clear()
        return seconds

    def stop(self) -> None:
        self._submit(("stop",))
        self._thread.join()

    def _submit(self, cmd: tuple) -> None:
        with self._lock:
            if self._error is not None:
                raise RuntimeError("The engine is not running.") from self._error
            self._commands.put(cmd)

    def generate(self, request: Request) -> list[Future]:
        n = len(request.keys)
        if request.keys.dtype != np.uint32 or request.keys.shape != (n, 2):
            raise ValueError("keys must be uint32 threefry key data shaped (n, 2).")
        if len(request.max_new_tokens) != n or len(request.temperatures) != n:
            raise ValueError("max_new_tokens and temperatures need one entry per key.")
        if not 1 <= n <= (1 if request.session is not None else self.cfg.max_group):
            raise ValueError(f"n={n} must be 1 for a continuation and <= {self.cfg.max_group}.")
        if min(request.max_new_tokens) < 1 or min(request.temperatures) <= 0:
            raise ValueError("max_new_tokens must be >= 1 and temperatures > 0.")
        futures = [Future() for _ in range(n)]
        self._submit(("generate", request, futures))
        return futures

    def release(self, session: int) -> None:
        self._submit(("release", session))

    def abort(self, sessions: Sequence[int]) -> None:
        self._submit(("abort", list(sessions)))

    def update_weights(self, params: dict, version: int) -> Future:
        """Swaps in ``params``: an ``nnx.to_pure_dict`` of the model state (trainer layout) or of
        any part of it, e.g. only the LoRA adapters, in any sharding, on any devices and in any
        float dtype, e.g. the trainer's FSDP-sharded float32 params. Each piece is cast to the
        engine's dtype where it lives and copied device to device (``_put``). The engine thread
        does the copies at its next call boundary, so pushes to several engines run at once.
        The future resolves to the push's timings and bytes moved."""
        future = Future()
        self._submit(("weights", params, version, future, time.perf_counter()))
        return future

    def score(self, token_lists: Sequence[Sequence[int]]) -> Future:
        if any(self.cfg.pad_id in t for t in token_lists):
            raise ValueError("score input contains pad_id, which the trainer forward masks out.")
        future = Future()
        self._submit(("score", [list(t) for t in token_lists], future))
        return future

    def _loop(self, ready: Future) -> None:
        try:
            with jax.set_mesh(self._mesh):
                ready.set_result(self._warmup())
                self._serve()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            self._fail_pending(exc)
            raise
        self._fail_pending(RuntimeError("The engine stopped."))

    def _fail_pending(self, exc: BaseException) -> None:
        """Fails every future the engine still owes: turns in flight and unprocessed commands.
        ``_submit`` refuses new commands from here on, so none can arrive after the drain."""
        with self._lock:
            self._error = exc
        pending = [s.turn.future for s in self._sessions.values() if s.turn is not None]
        commands = [self._command]
        while not self._commands.empty():
            commands.append(self._commands.get())
        for cmd in commands:
            for x in cmd:
                pending += [f for f in (x if isinstance(x, list) else [x]) if isinstance(f, Future)]
        for future in pending:
            if not future.done():
                future.set_exception(exc)

    def _serve(self) -> None:
        while True:
            idle = not self._extend_queue and not self._decoding and not self._inflight
            if not self._drain(block=idle):
                return
            if self._extend_queue:
                self._step_extend()
            dispatched = self._dispatch_decode()
            # The next call is queued on the device before the host waits for this one.
            if self._inflight and (len(self._inflight) > 1 or not dispatched):
                self._process_decode()

    def _drain(self, block: bool) -> bool:
        while True:
            try:
                cmd = self._commands.get(block=block)
            except queue.Empty:
                return True
            block = False
            self._command = cmd
            kind = cmd[0]
            if kind == "stop":
                return False
            if kind == "generate":
                self._admit(cmd[1], cmd[2])
            elif kind == "release":
                self._release(self._sessions[cmd[1]])
            elif kind == "abort":
                for sid in cmd[1]:
                    self._abort(self._sessions[sid])
            elif kind == "weights":
                cmd[3].set_result(self._set_weights(cmd[1], cmd[2], cmd[4]))
            elif kind == "score":
                cmd[2].set_result(self._run_score(cmd[1]))
            # A handled command holds nothing alive, e.g. pushed params while the engine waits.
            self._command = cmd = ()

    def _set_weights(self, params: dict, version: int, submitted: float) -> dict:
        """Receives ``params`` bucket by bucket and writes each leaf into its live buffer in place:
        a push holds one bucket beside the inference state, not a second copy of it. The engine
        thread dispatches no decode call meanwhile, so every leaf changes version between the same
        two decode calls."""
        t0 = time.perf_counter()
        abstract = jax.tree.leaves(self._abstract)
        moved = collections.Counter()
        order, xs = [], []
        for path, x in jax.tree_util.tree_flatten_with_path(params)[0]:
            i = self._index.get(_key(path))
            if i is None or x.shape != abstract[i].shape:
                raise ValueError(f"{jax.tree_util.keystr(path)}: not a model leaf of this shape")
            via = "p2p" if _crosses(x, abstract[i].sharding) else "local"
            moved[f"{via}_bytes"] += x.size * jnp.dtype(abstract[i].dtype).itemsize
            order.append(i)
            xs.append(x)
        buckets = _put_buckets(
            xs,
            [abstract[i].sharding for i in order],
            [abstract[i].dtype for i in order],
            self.cfg.push_bucket_bytes,
        )
        wait_s = 0.0
        waited = False
        for leaves, placed in buckets:
            if not waited:
                # The first bucket travels while the decode call in flight runs; it reads the
                # live buffers, so the first write waits for it.
                t = time.perf_counter()
                jax.block_until_ready([call.out for call in self._inflight])
                wait_s, waited = time.perf_counter() - t, True
            for k, x in zip(leaves, placed):
                i = order[k]
                self._state[i] = self._write[i](self._state[i], x)
        t1 = time.perf_counter()
        jax.block_until_ready([self._state[i] for i in order])
        self._version = version
        return dict(
            version=version, leaves=len(order), queue_s=t0 - submitted, put_s=t1 - t0 - wait_s,
            wait_s=wait_s, cast_s=time.perf_counter() - t1, **moved,
        )

    def _new_session(self, tokens: list[int]) -> _Session:
        s = _Session(
            next(self._ids), tokens, np.zeros(self._max_pages, np.int32), self._free_slots.pop()
        )
        self._sessions[s.id] = s
        return s

    def _admit(self, req: Request, futures: list[Future]) -> None:
        """Every future of the request fails here or becomes one session's turn future."""
        lead = None if req.session is None else self._sessions[req.session]
        base = 0 if lead is None else len(lead.tokens)
        if lead is not None and lead.turn is not None:
            error = ValueError(f"Session {lead.id} is still generating.")
        elif base + len(req.tokens) + max(req.max_new_tokens) > self.cfg.max_context:
            error = ValueError(f"Request exceeds max_context={self.cfg.max_context}.")
        elif lead is None and len(futures) > len(self._free_slots):
            error = ValueError(f"More than max_sessions={self.cfg.max_sessions}.")
        else:
            error = None
        if error is not None:
            for future in futures:
                future.set_exception(error)
            return
        if lead is None:
            lead = self._new_session(list(req.tokens))
            lead.forks = [self._new_session(list(req.tokens)) for _ in futures[1:]]
        else:
            lead.tokens.extend(req.tokens)
        rows = [lead, *lead.forks], futures, req.keys, req.max_new_tokens, req.temperatures
        for s, future, key_data, max_new, temp in zip(*rows, strict=True):
            s.turn = _Turn(future, max_new, temp, key_data, req.stop_at_eos)
        self._extend_queue.append(lead)

    def _alloc(self, s: _Session, num_tokens: int) -> None:
        need = -(-num_tokens // self.cfg.page_size) - len(s.pages)
        while need > len(self._free):
            self._evict_one(s, need - len(self._free))
        for _ in range(need):
            page = self._free.pop()
            self._refs[page] = 1
            s.page_row[len(s.pages)] = page
            s.pages.append(page)

    def _drop_pages(self, s: _Session, keep: int) -> None:
        for page in s.pages[keep:]:
            self._refs[page] -= 1
            if self._refs[page] == 0:
                self._free.append(page)
        s.page_row[keep : len(s.pages)] = 0
        s.pages = s.pages[:keep]
        s.length = min(s.length, keep * self.cfg.page_size)

    def _evict_one(self, keep: _Session, pages: int) -> None:
        """Frees ``pages`` tail pages of the least recently used idle session, else of the
        unadmitted session last in the extend queue; it re-extends the dropped tail when admitted.
        DeltaNet state cannot be rewound, so a model with DeltaNet layers drops whole sessions.
        Admission reserves every page an admitted session can need, so one is always found.
        """
        idle = [s for s in self._sessions.values() if s.turn is None and s.pages]
        waiting = [s for s in self._extend_queue if not s.admitted and s is not keep and s.pages]
        if idle:
            victim = min(idle, key=lambda s: s.last_used)
            self.stats["evict_idle"] += 1
        elif waiting:
            victim = waiting[-1]
            self.stats["evict_waiting"] += 1
        else:
            raise OutOfPages("An admitted session outgrew its reserved pages.")
        kept = 0 if self._linear else max(0, len(victim.pages) - pages)
        self.stats["evicted_tokens"] += victim.length - min(
            victim.length, kept * self.cfg.page_size
        )
        self._drop_pages(victim, kept)

    def _future_pages(self, s: _Session) -> int:
        """Pages ``s`` and its not yet extended forks may still allocate before their turn ends;
        a fork will share the lead's full prompt pages."""
        S = self.cfg.page_size
        pages = lambda x, have: max(0, -(-(len(x.tokens) + x.turn.remaining) // S) - have)
        shared = len(s.tokens) // S
        return pages(s, len(s.pages)) + sum(pages(f, shared) for f in s.forks)

    def _admissible(self, s: _Session) -> bool:
        """The one admission rule: ``s`` starts its turn only if its future pages fit in the free
        pages plus those held by unadmitted sessions only, after the reservations of every
        admitted session."""
        held = {p for x in self._sessions.values() if x.admitted or x is s for p in x.pages}
        evictable = {p for x in self._sessions.values() for p in x.pages} - held
        reserved = sum(self._future_pages(x) for x in self._sessions.values() if x.admitted)
        return self._future_pages(s) <= len(self._free) + len(evictable) - reserved

    def _release(self, s: _Session) -> None:
        if s.turn is not None:
            raise ValueError(f"Session {s.id} is still generating; abort it instead.")
        self._drop_pages(s, 0)
        self._free_slots.append(s.slot)
        del self._sessions[s.id]

    def _abort(self, s: _Session) -> None:
        if s.turn is not None:
            if s in self._extend_queue:
                self._extend_queue.remove(s)
            for f in [s, *s.forks]:
                self._finish(f, "abort")
        for f in [s, *s.forks]:
            self._release(f)

    def _finish(self, s: _Session, reason: str) -> None:
        t = s.turn
        s.turn = None
        s.admitted = False
        self._decoding.pop(s.id, None)
        s.last_used = time.monotonic()
        t.future.set_result(Completion(s.id, t.tokens, t.logprobs, t.versions, reason))

    def _record(self, s: _Session, toks, logps, version: int) -> None:
        t = s.turn
        s.tokens.extend(toks)
        t.tokens.extend(toks)
        t.logprobs.extend(logps)
        t.versions.extend([version] * len(toks))
        t.remaining -= len(toks)
        if t.stop_at_eos and toks[-1] in self._eos:
            self._finish(s, "stop")
        elif t.remaining == 0:
            self._finish(s, "length")
        else:
            self._decoding[s.id] = s

    def _step_extend(self) -> None:
        cap = self.cfg.extend_buckets[-1]
        S, A = self.cfg.page_size, self._align
        items, used, rows = [], 0, 0
        while self._extend_queue:
            s = self._extend_queue[0]
            todo = len(s.tokens) - s.length
            room = (cap - used) // A * A
            take = todo if -(-todo // A) * A <= room else room // max(A, S) * max(A, S)
            final = take == todo
            new_rows = 1 + len(s.forks) if final else 0
            # Only tokens and rows bound an extend; _forks(T) sizes the forks' writes to match.
            if take <= 0 or rows + new_rows > self.cfg.extend_rows:
                break
            if not s.admitted:
                if not self._admissible(s):
                    break
                s.admitted = True
            self._extend_queue.popleft()
            self._alloc(s, s.length + take)
            if final:
                for f in s.forks:
                    self._alloc_fork(s, f)
            items.append((s, s.length, s.length + take, final))
            used += -(-take // A) * A
            rows += new_rows
        if not items:
            if not any(x.admitted for x in self._sessions.values()):
                raise OutOfPages(
                    f"Session {self._extend_queue[0].id} does not fit in the page pool."
                )
            return
        T = next(b for b in self.cfg.extend_buckets if b >= used)
        tok_R, logp_R = self._run_extend_call(self._extend_inputs(items, T))
        self.stats["extend_calls"] += 1
        self.stats["extend_tokens"] += used
        r = 0
        for s, start, end, final in items:
            s.length = end
            if not final:
                self._extend_queue.appendleft(s)
                continue
            for f in [s, *s.forks]:
                f.length = end
                self._record(f, [int(tok_R[r])], [float(logp_R[r])], self._version)
                r += 1
            s.forks = []

    def _alloc_fork(self, lead: _Session, fork: _Session) -> None:
        """Shares the lead's full prompt pages; the partial last page gets a private copy."""
        full = len(lead.tokens) // self.cfg.page_size
        for page in lead.pages[:full]:
            self._refs[page] += 1
            fork.page_row[len(fork.pages)] = page
            fork.pages.append(page)
        fork.admitted = True
        self._alloc(fork, len(lead.tokens))

    def _forks(self, T: int) -> int:
        """The most forks an extend of ``T`` tokens carries: fewer than ``extend_rows`` rows, and
        each forked lead takes at least ``_align`` of the tokens."""
        return min(self.cfg.extend_rows, T // self._align * (self.cfg.max_group - 1))

    def _extend_inputs(self, items, T: int):
        S, Q, A = self.cfg.page_size, self._block_q, self._align
        N = T // Q
        R = self.cfg.extend_rows
        W = T + self._forks(T) * S  # a fork's private copy of the prompt's partial last page
        tokens = np.zeros(T, np.int32)
        positions = np.zeros(T, np.int32)
        write_src = np.arange(W, dtype=np.int32) % T
        write_slot = self.cfg.num_pages * S + np.arange(W, dtype=np.int32)
        page_table = np.zeros((N, self._max_pages), np.int32)
        q_pos = np.zeros(N, np.int32)
        kv_len = np.zeros(N, np.int32)
        sample_idx = np.zeros(R, np.int32)
        temp = np.ones(R, np.float32)
        key_data = np.zeros((R, 2), np.uint32)
        o, r, w = 0, 0, T
        for s, start, end, final in items:
            n = end - start
            pos = np.arange(start, end, dtype=np.int32)
            tokens[o : o + n] = s.tokens[start:end]
            positions[o : o + n] = pos
            write_slot[o : o + n] = s.page_row[pos // S] * S + pos % S
            for j in range(-(-n // Q)):
                b = o // Q + j
                page_table[b] = s.page_row
                q_pos[b] = start + j * Q
                kv_len[b] = min(end, start + (j + 1) * Q)
            if final:
                tail = np.arange(end // S * S, end, dtype=np.int32)
                for f in [s, *s.forks]:
                    sample_idx[r] = o + n - 1
                    temp[r] = f.turn.temperature
                    key_data[r] = f.turn.key_data
                    r += 1
                    if f is not s:
                        write_src[w : w + len(tail)] = o + tail - start
                        write_slot[w : w + len(tail)] = f.page_row[tail // S] * S + tail % S
                        w += len(tail)
            o += -(-n // A) * A
        linear = self._linear_extend(items, T) if self._linear else None
        args = (
            tokens,
            positions,
            write_src,
            write_slot,
            page_table,
            q_pos,
            kv_len,
            sample_idx,
            temp,
            key_data,
            linear,
        )
        return args

    def _linear_extend(self, items, T: int) -> LinearExtend:
        """DeltaNet metadata for the packed batch; see ``omegalax.models.qwen3_5.cache``."""
        K, A, C = self._conv_k, self._align, _DELTANET_CHUNK
        K1 = K - 1
        W = T // A + self._forks(T)
        zero_row = T + steps.ZERO_SLOT * K1
        F = T // A * K1
        valid = np.zeros(T, bool)
        conv_fix = T + np.arange(F, dtype=np.int32)
        conv_src = np.full((F, K), zero_row, np.int32)
        conv_out_src = np.full((W, K1), zero_row, np.int32)
        write_slot = self.cfg.max_sessions + 2 + np.arange(W, dtype=np.int32)
        init_slot = np.zeros(T // A, np.int32)
        init_idx = np.full((1, T // C), -1, np.int32)
        final_chunk = np.zeros(W, np.int32)

        def rows(pos, s, start, o):
            prev = np.where(pos >= 0, T + s.slot * K1 + pos - (start - K1), zero_row)
            return np.where(pos >= start, o + pos - start, prev).astype(np.int32)

        o, w = 0, 0
        for i, (s, start, end, final) in enumerate(items):
            n = end - start
            valid[o : o + n] = True
            head = np.arange(min(n, K1))
            conv_fix[i * K1 : i * K1 + len(head)] = o + head
            conv_src[i * K1 : i * K1 + len(head)] = rows(
                start + head[:, None] - K1 + np.arange(K), s, start, o
            )
            init_idx[0, o // C] = i
            init_slot[i] = steps.ZERO_SLOT if start == 0 else s.slot
            out_rows = rows(end - K1 + np.arange(K1), s, start, o)
            for f in [s, *s.forks] if final else [s]:
                write_slot[w] = f.slot
                final_chunk[w] = (o + n - 1) // C
                conv_out_src[w] = out_rows
                w += 1
            o += -(-n // A) * A
        return LinearExtend(
            valid, conv_fix, conv_src, conv_out_src, write_slot, init_slot, init_idx, final_chunk
        )

    def _run_extend_call(self, args):
        t = time.perf_counter()
        self._pools, tok_R, logp_R = self._extend[args[0].shape[0]](
            self._state, self._pools, *args
        )
        tok_R, logp_R = np.asarray(tok_R), np.asarray(logp_R)
        self.stats["extend_s"] += time.perf_counter() - t
        return tok_R, logp_R

    def _dispatch_decode(self) -> bool:
        """Queues one decode call without waiting for the previous one. A turn with a call in
        flight continues from the device carry; one that may end in that call by length is left
        out, so only a turn that samples EOS runs one more call, masked."""
        K = self.cfg.decode_steps
        live = [s for s in self._decoding.values() if s.turn.remaining > s.turn.inflight * K]
        # The oldest sessions decode first; the rest wait for a call with room in the largest bucket.
        rows = sorted(live, key=lambda s: s.id)[: self.cfg.decode_buckets[-1]]
        if not rows:
            return False
        for s in rows:
            self._alloc(s, s.length + min((s.turn.inflight + 1) * K, s.turn.remaining))
        B = next(b for b in self.cfg.decode_buckets if b >= len(rows))
        t = time.perf_counter()
        out = self._decode_call(self._decode_inputs(rows, B))
        self.stats["decode_s"] += time.perf_counter() - t
        for s in rows:
            s.turn.inflight += 1
        self._inflight.append(_DecodeCall([(s, s.turn) for s in rows], out, self._version))
        self.stats["decode_calls"] += 1
        self.stats["decode_row_steps"] += K * B
        self.stats["decode_rows"] += len(rows)
        # Per call: sessions with a turn (decoding, or waiting for an extend) and all sessions
        # (the rest are between turns, i.e. waiting for the client).
        self.stats["decode_turns"] += sum(s.turn is not None for s in self._sessions.values())
        self.stats["decode_sessions"] += len(self._sessions)
        return True

    def _process_decode(self) -> None:
        call = self._inflight.popleft()
        t = time.perf_counter()
        tok_KB, logp_KB, valid_KB = (np.asarray(x) for x in call.out)
        self.stats["decode_s"] += time.perf_counter() - t
        counts = valid_KB.sum(axis=0)
        for b, (s, turn) in enumerate(call.rows):
            turn.inflight -= 1
            if s.turn is not turn:
                self.stats["decode_masked_rows"] += 1
                continue
            n = int(counts[b])
            self.stats["decode_tokens"] += n
            s.length += n
            self._record(s, tok_KB[:n, b].tolist(), logp_KB[:n, b].tolist(), call.version)

    def _decode_inputs(self, rows, B: int):
        tok = np.zeros(B, np.int32)
        pos = np.zeros(B, np.int32)
        remaining = np.zeros(B, np.int32)
        carried = np.zeros(B, bool)
        temp = np.ones(B, np.float32)
        key_data = np.zeros((B, 2), np.uint32)
        stop = np.zeros(B, bool)
        page_table = np.zeros((B, self._max_pages), np.int32)
        slot = np.full(B, steps.TRASH_SLOT, np.int32)
        for b, s in enumerate(rows):
            tok[b] = s.tokens[-1]
            pos[b] = s.length
            remaining[b] = s.turn.remaining
            carried[b] = s.turn.inflight > 0
            temp[b] = s.turn.temperature
            key_data[b] = s.turn.key_data
            stop[b] = s.turn.stop_at_eos
            page_table[b] = s.page_row
            slot[b] = s.slot
        return tok, pos, remaining, carried, temp, key_data, stop, page_table, slot

    def _decode_call(self, args) -> list[jax.Array]:
        self._pools, self._carry, *out = self._decode[args[0].shape[0]](
            self._state, self._pools, self._carry, *args, self._eos
        )
        return out

    def _run_score(self, token_lists: list[list[int]]) -> list[np.ndarray]:
        T = max(len(t) for t in token_lists)
        T = max(128, 1 << (T - 1).bit_length())
        B = 1 << (len(token_lists) - 1).bit_length()
        tokens = np.full((B, T), self.cfg.pad_id, np.int32)
        for b, t in enumerate(token_lists):
            tokens[b, : len(t)] = t
        state = list(self._state)
        restored = self._to_trainer_order([state[i] for i in self._reordered])
        for i, x in zip(self._reordered, restored):
            state[i] = x
        logp_BT = np.asarray(self._score(state, tokens, pad_id=self.cfg.pad_id))
        return [logp_BT[b, : len(t) - 1] for b, t in enumerate(token_lists)]
