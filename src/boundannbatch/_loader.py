"""``Loader`` — streams matched batches from one primary :class:`Stream` plus named linked streams.

The primary draws a per-batch class schedule ∝ its weights via an annbatch
:class:`~annbatch.samplers.ClassSampler`; every link replays that schedule onto its own cells via a
:class:`~boundannbatch._bound_sampler.BoundClassSampler`, matched on its ``match_on`` columns.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from copy import deepcopy

import anndata as ad
import numpy as np
import pandas as pd
from annbatch import Loader as AnnbatchLoader  # annbatch's low-level loader (not boundannbatch's `Loader`)
from annbatch.samplers import ClassSampler
from anndata.acc import A, LayerAcc

from boundannbatch._bound_sampler import BoundClassSampler
from boundannbatch._io import open_adata
from boundannbatch._schema import (
    _LEAVES,
    _PRIMARY,
    _ROWS,
    Rep,
    SamplerParams,
    Stream,
    validate_links,
    weight_vector,
)
from boundannbatch._source import Source, _Factorized, build_sources, resolve_source

__all__ = ["Loader"]


def _out_key(ref: Rep) -> str:
    """The key annbatch yields rep ``ref`` under, derived from its JSON path as annbatch does.

    annbatch keys its outputs by this string only; it never leaves the loader, which yields by accessor.
    """
    path = list(A.to_json(ref))
    return "X" if path == ["layers", None] else ".".join(map(str, path))


class Loader:
    """An infinite stream of matched batches — the primary plus its links, keyed by stream name.

    A batch is ``{stream name: {rep: rows}}`` for the primary and every link, keyed by the stream's
    :mod:`anndata.acc` references (``batch["primary"][A.obsm["X_pca"]]``), plus ``"leaves"``
    (``{stream name: <group_by tuple>}`` — the group each stream drew) and ``"rows"`` (``{stream name:
    <int64 global rows>}``, aligned with the reps; a row indexes the source's files concatenated in order). Side arrays keyed by group (a
    perturbation encoding, a dose vector) are the *consumer's*: index them with that leaf.

    A fresh epoch rolls each pass; :meth:`set_n_iters` only inserts a pause point, it never restarts.
    Streams address their data by ``source_key`` into ``sources``; each key resolves to one
    ``Source`` owning that dataset's obs factorization, shared by every stream
    naming it. :meth:`from_paths` builds that mapping from zarr or ``.h5ad`` paths.

    Every stream reads with ``sampler``. ``stream_samplers`` gives a named stream its own
    :class:`~boundannbatch.SamplerParams` instead; that entry replaces ``sampler`` for the stream rather than
    merging with it, so it repeats ``batch_size`` and ``preload_nchunks``.
    """

    def __init__(
        self,
        sources: Mapping[str, ad.AnnData | list[ad.AnnData]],
        *,
        primary: Stream,
        links: Mapping[str, Stream] | None = None,
        seed: int = 0,
        to: str | None = None,
        preload_to_gpu: bool = False,
        sampler: SamplerParams | Mapping[str, int],
        stream_samplers: Mapping[str, SamplerParams | Mapping[str, int]] | None = None,
    ) -> None:
        links = dict(links or {})
        validate_links(primary, links)
        self._streams: dict[str, Stream] = {_PRIMARY: primary, **links}
        self._links: list[str] = list(links)
        self._preload_to_gpu = preload_to_gpu
        self._to = to  # loader-global backend for every stream's annbatch loader

        self._sources: dict[str, Source] = build_sources(sources)
        for name, s in self._streams.items():
            for k in s.source_keys:
                if k not in self._sources:
                    raise ValueError(f"stream {name!r}: source_key {k!r} not in sources {sorted(self._sources)}.")

        # Every stream reads with `sampler` unless `stream_samplers` names it.
        stream_samplers = dict(stream_samplers or {})
        unknown = set(stream_samplers) - set(self._streams)
        if unknown:
            raise ValueError(
                f"stream_samplers name unknown stream(s) {sorted(unknown)}; streams are {sorted(self._streams)}."
            )
        self._cfg: dict[str, SamplerParams] = {}
        for name, s in self._streams.items():
            if not s.reps:
                # ponytail: no metadata-only training stream — the annbatch loader reading the reps IS what advances
                # the sampler, so a repless stream would yield {} forever (and no label). Wire the sampler up
                # standalone if a label-only training stream ever has a use.
                raise ValueError(
                    f"stream {name!r} has no reps: metadata-only streams are EvalLoader-only (the training "
                    "Loader streams cells). Give it a rep, or iterate it with EvalLoader."
                )
            eff = stream_samplers.get(name, sampler)
            eff = eff if isinstance(eff, SamplerParams) else SamplerParams(**eff)
            if s.in_memory and eff.chunk_size != 1:
                raise ValueError(
                    f"stream {name!r} is in_memory but chunk_size={eff.chunk_size}: an in-memory stream is read "
                    "from RAM in one shot and must use chunk_size=1."
                )
            self._cfg[name] = eff
        self._root_batch_size = self._cfg[_PRIMARY].batch_size

        # One RNG per stream, spawned off default_rng(seed). Samplers deepcopy (never advance) these, so a
        # stream's oracle/target/link samplers start identical, stay in lockstep, and are seed-reproducible.
        rng = np.random.default_rng(seed)
        self._rngs: dict[str, np.random.Generator] = dict(
            zip(sorted(self._streams), rng.spawn(len(self._streams)), strict=True)
        )

        # Per stream: resolve its Source (materializing an in_memory stream), then pull its categorical /
        # weights / leaves from obs alone — no cell matrices. Sources sharing a key factorize once.
        self._union_cache: dict[tuple[str, ...], Source] = {}
        self._resolved: dict[str, Source] = {}
        self._f: dict[str, _Factorized] = {}
        self._w: dict[str, np.ndarray] = {}
        for name, s in self._streams.items():
            base = resolve_source(self._sources, s, self._union_cache)
            src = base.materialize(s) if s.in_memory else base
            self._resolved[name] = src
            self._f[name] = f = src.factorize(s.group_by)
            self._w[name] = weight_vector(s.weights, f.leaves)

        # Epoch length: eligible primary rows (leaf weight > 0) // its batch_size, so rows a zero weight
        # excludes never lengthen a pass. The underlying stream is *always* infinite — it rolls a fresh epoch
        # of this length each pass — and ``n_iters`` never touches the samplers, so the schedule is
        # independent of any cap.
        n_root_obs = int(np.count_nonzero(self._w[_PRIMARY][self._f[_PRIMARY].codes]))
        self.n_batches = self._pass_len = max(1, n_root_obs // self._root_batch_size)
        self.n_iters: int | None = None

        # The primary's sampler is the oracle; the primary's loader and each link's inner deepcopy it. Every
        # sampler that must agree within a pass IS a deepcopy of one seeded oracle — that is what keeps them in
        # lockstep and lets a pickled loader resume the same stream.
        self._oracle_sampler = self._new_class_sampler(_PRIMARY)
        self._loaders: dict[str, AnnbatchLoader] = {
            _PRIMARY: self._build_loader(_PRIMARY, deepcopy(self._oracle_sampler))
        }
        for name in self._links:
            # match_on set → bound to the primary's per-batch class; match_on=() → an independent
            # (unconditional) draw from the link's own weights.
            link_sampler = (
                self._new_bound_sampler(name) if self._streams[name].match_on else self._new_class_sampler(name)
            )
            self._loaders[name] = self._build_loader(name, link_sampler)

        self._iters: dict[str, Iterator[dict]] | None = None
        self._pos = 0  # position within the current epoch (drives the epoch roll)
        self._since_pause = 0  # batches yielded since the last StopIteration, vs ``n_iters``

    def set_n_iters(self, n_iters: int | None) -> Loader:
        """Yield ``n_iters`` batches per pass (``None`` ⇒ never stop). Returns ``self``.

        This is a *pause point*, not a restart: the underlying stream is one infinite schedule, so after a
        pass ends the next ``for`` loop resumes where it left off rather than replaying the same batches.
        """
        if n_iters is not None and n_iters < 1:
            raise ValueError(f"n_iters must be a positive integer or None (got {n_iters!r}).")
        self.n_iters = n_iters
        self._since_pause = 0
        return self

    # ── construction ─────────────────────────────────────────────────────────
    @classmethod
    def from_paths(
        cls,
        paths: Mapping[str, str | list[str]],
        *,
        primary: Stream,
        links: Mapping[str, Stream] | None = None,
        seed: int = 0,
        to: str | None = None,
        preload_to_gpu: bool = False,
        sampler: SamplerParams | Mapping[str, int],
        stream_samplers: Mapping[str, SamplerParams | Mapping[str, int]] | None = None,
    ) -> Loader:
        """Build a :class:`Loader` from ``{source_key: path | [paths]}`` (zarr opened backed, or ``.h5ad``).

        Each path is opened reading only the **union** of the reps and the ``group_by`` / ``match_on``
        columns of the streams naming that ``source_key`` (via :func:`~boundannbatch.open_adata`) — so obs
        columns nobody groups on are never touched. Everything else matches :class:`Loader`.
        """
        streams = {_PRIMARY: primary, **dict(links or {})}
        refs: dict[str, dict] = {}  # per source_key, an ordered set of references
        for s in streams.values():
            for k in s.source_keys:
                # match_on is a subset of group_by, so group_by covers the columns links match on
                refs.setdefault(k, {}).update(dict.fromkeys([*s.reps, *(A.obs[c] for c in s.group_by)]))
        sources = {
            k: open_adata(p, *refs.get(k, ()))
            if isinstance(p, str | os.PathLike)
            else [open_adata(q, *refs.get(k, ())) for q in p]
            for k, p in dict(paths).items()
        }
        return cls(
            sources,
            primary=primary,
            links=links,
            seed=seed,
            to=to,
            preload_to_gpu=preload_to_gpu,
            sampler=sampler,
            stream_samplers=stream_samplers,
        )

    def _new_class_sampler(self, name: str) -> ClassSampler:
        cfg = self._cfg[name]
        try:  # annbatch enforces its own run-length rule for chunk>1; forward with stream context
            return ClassSampler(
                chunk_size=cfg.chunk_size,
                preload_nchunks=cfg.preload_nchunks,
                batch_size=cfg.batch_size,
                classes=self._f[name].cats,
                num_samples=self._pass_len * cfg.batch_size,
                class_weights=self._w[name],
                drop_last=True,
                rng=deepcopy(self._rngs[name]),
            )
        except ValueError as e:
            raise ValueError(f"stream {name!r}: {e}") from e

    def _new_bound_sampler(self, name: str) -> BoundClassSampler:
        # Inner = a deepcopy of the oracle (same per-batch schedule). Bind on the shared ``match_on`` columns;
        # the link's own weights (0 = excluded) pick which of its leaves is drawn within each matched context.
        cfg, cats = self._cfg[name], self._f[name].cats
        primary, link = self._streams[_PRIMARY], self._streams[name]
        try:
            return BoundClassSampler(
                deepcopy(self._oracle_sampler),
                cfg.chunk_size,
                cfg.preload_nchunks,
                cfg.batch_size,
                inner_classes=self._f[_PRIMARY].cats,
                classes=cats,
                # primary tuple position → link tuple position, per shared ``match_on`` column
                on={primary.group_by.index(c): link.group_by.index(c) for c in link.match_on},
                class_weights=self._w[name],
                rng=deepcopy(self._rngs[name]),
            )
        except ValueError as e:
            raise ValueError(f"stream {name!r}: {e}") from e

    def _build_loader(self, name: str, sampler: ClassSampler | BoundClassSampler) -> AnnbatchLoader:
        # One annbatch Loader per stream, yielding every rep of a batch together plus its global rows (`index`).
        src, s = self._resolved[name], self._streams[name]
        backings = {ref: src.rep(ref) for ref in s.reps}
        # X and layers share the var axis; obsm-only reps need none
        n_vars = next((b[0].shape[1] for ref, b in backings.items() if isinstance(ref, LayerAcc)), 0)
        var = pd.DataFrame(index=pd.RangeIndex(n_vars).astype(str))
        adatas = []
        for i in range(len(src.adatas)):
            n_obs = next(iter(backings.values()))[i].shape[0]
            a = ad.AnnData(obs=pd.DataFrame(index=pd.RangeIndex(n_obs).astype(str)), var=var)
            for ref, b in backings.items():
                a[ref] = b[i]
            adatas.append(a)
        base = AnnbatchLoader(
            batch_sampler=sampler, return_index=True, to=self._to, preload_to_gpu=self._preload_to_gpu
        )
        return base.add_adatas(adatas)

    # ── pickling ─────────────────────────────────────────────────────────────
    def __getstate__(self) -> dict[str, object]:
        """Pickle without the live annbatch iterators (generators aren't picklable).

        The sampler RNG state is kept, so the next ``__next__`` rebuilds a fresh pass resuming the same stream.
        """
        state = self.__dict__.copy()
        state["_iters"] = None
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._iters = None  # force a fresh pass on the next `__next__`, using the restored sampler RNG

    # ── iteration ──────────────────────────────────────────────────────────
    def __iter__(self) -> Loader:
        # A new pass yields ``n_iters`` again even if the last one was cut at ``n_iters`` without drawing the
        # StopIteration (Lightning stops at ``len()``), which would otherwise make every other pass empty.
        self._since_pause = 0
        return self

    # ponytail: no __len__ — the loader is an infinite stream that ``n_iters`` merely pauses, and a len()
    # that raises half the time is worse than none. Read ``n_iters`` / ``n_batches`` directly if you need a count.

    def _stream_next(self, name: str) -> tuple[dict, np.ndarray, tuple]:
        """A stream's aligned reps ``{rep: rows}``, its global ``rows`` and the ``leaf`` it drew.

        One annbatch loader reads every rep of the batch, so they are aligned. A batch is one class, so its first row's
        leaf code is the batch's leaf.
        """
        batch = next(self._iters[name])
        reps, rows = {ref: batch[_out_key(ref)] for ref in self._streams[name].reps}, batch["index"]
        f = self._f[name]
        leaf = f.leaves[f.codes[rows[0]]]
        # an in-memory stream reads a materialized subset; report the rows of the source it was cut from
        global_rows = self._resolved[name].global_rows
        return reps, rows if global_rows is None else global_rows[rows], leaf

    def __next__(self) -> dict[str, dict]:
        if self.n_iters is not None and self._since_pause >= self.n_iters:
            self._since_pause = 0  # pause here; the next pass resumes the same stream, it does not replay
            raise StopIteration
        if self._iters is None or self._pos >= self._pass_len:
            # (Re)build one iterator per stream from the advancing sampler RNG — a fresh reproducible
            # epoch (first pass, next epoch, or resume after unpickling). Independent of ``n_iters``: a pause
            # mid-epoch leaves ``_pos`` alone, so the next pass picks the epoch up where it stopped.
            self._iters = {name: iter(ld) for name, ld in self._loaders.items()}
            self._pos = 0
        self._pos += 1
        self._since_pause += 1

        # One entry per streamed stream, keyed by name: the primary is the target, each link a source.
        out: dict = {}
        leaves: dict = {}
        rows: dict = {}
        for name in (_PRIMARY, *self._links):
            out[name], rows[name], leaves[name] = self._stream_next(name)  # leaf: the stream's group_by tuple
        out[_LEAVES] = leaves  # the group each stream drew this batch — index your own encodings with it
        out[_ROWS] = rows  # the global rows each stream read, aligned with its reps
        return out
