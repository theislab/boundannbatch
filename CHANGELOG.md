# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [0.5.1] - 2026-12-18

### Fixed

- `Loader.n_batches` and the epoch count only rows of positively weighted leaves, so zero-weight rows no longer lengthen a pass

### Changed

- `open_adata` reads with `anndata_utils.read_anndata`; adds `anndata-utils>=0.2`

## [0.5.0] - 2026-12-09

### Removed

- `uns_keys=` of `open_adata`: pass `A.uns[k]` references instead

## [0.4.0] - 2026-12-09

### Removed

- `open_source`: open each store with `open_adata`. `Loader.from_paths` still takes a path or a list of paths per source
- `missing=` of `open_adata`: a store lacking a reference always raises

## [0.3.0] - 2026-12-08

### Changed

- `open_adata` and `open_source` read an uns entry from an `A.uns[k]` reference, like any other part. Requires anndata 0.14, so Python 3.13
- Arrays are placed on an AnnData with `adata[ref] = ...`

### Deprecated

- `uns_keys=` of `open_adata` and `open_source`: pass `A.uns[k]` references instead

## [0.2.2] - 2026-12-05

### Fixed

- `batch["rows"]` of an `in_memory` stream are its source's global rows; they were positions in the materialized subset

### Changed

- A training stream reads all its reps through one annbatch loader (annbatch's multiple outputs) and takes its rows from annbatch's `index`, instead of one loader per rep. Requires annbatch 0.4

## [0.2.1] - 2026-12-04

### Fixed

- `Loader(n_iters=...)`: a pass cut at `n_iters` without drawing the `StopIteration` (Lightning stops at `len()`) no longer leaves the next pass empty

## [0.2.0] - 2026-11-26

### Changed

- `SamplerParams` is a frozen dataclass instead of a pydantic model; a bad value raises `ValueError`, an unknown key `TypeError`
- `EvalLoader(subsample=...)` takes `"head"` or `"random"`; the callable form is removed
- An annbatch `DatasetCollection` is no longer accepted as a source value (it never streamed)
- Dependencies: `zarrs` comes through `annbatch[zarrs]`; `scipy` is test-only

## [0.1.0] - 2026-11-25

### Changed

- Split out of `scfit.data` (scfit 0.0.14) into its own package: `from scfit.data import Loader` is now `from boundannbatch import Loader`. Earlier history is in [scfit's changelog](https://github.com/theislab/modelbinder/blob/v0.0.14/CHANGELOG.md)
- torch is optional (`pip install boundannbatch[torch]`), needed only for `EvalLoader(to="torch")`
