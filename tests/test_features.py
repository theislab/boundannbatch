"""``Stream(features=...)``: files with different genes in one stream, each placed by its var_names."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr
from anndata.acc import A

from boundannbatch import Loader, Stream

VOCAB = ["g1", "g3", "g5"]


def _file(genes: list[str], ds: str, n: int, seed: int) -> ad.AnnData:
    x = sp.random(n, len(genes), density=0.5, format="csr", dtype=np.float32, rng=np.random.default_rng(seed))
    return ad.AnnData(
        X=x, obs=pd.DataFrame({"ds": [ds] * n}, index=[f"{ds}{i}" for i in range(n)]), var=pd.DataFrame(index=genes)
    )


@pytest.mark.parametrize("backed", [False, True], ids=["in-memory", "zarr"])
def test_files_with_different_genes_stream_in_the_vocabulary(tmp_path, backed: bool):
    files = [_file(["g3", "g1", "g0"], "a", 12, 0), _file(["g0", "g4", "g5", "g3"], "b", 12, 1)]
    expected = {f.obs["ds"].iloc[0]: f.to_df().reindex(columns=VOCAB, fill_value=0.0) for f in files}
    if backed:
        for i, f in enumerate(files):
            f.write_zarr(tmp_path / f"{i}.zarr")
        files = [
            ad.AnnData(X=ad.io.sparse_dataset(zarr.open_group(tmp_path / f"{i}.zarr")["X"]), obs=f.obs, var=f.var)
            for i, f in enumerate(files)
        ]
    loader = Loader(
        {"d": files},
        primary=Stream("d", reps=A.X, group_by=("ds",), features={A.X: VOCAB}),
        sampler={"batch_size": 4, "chunk_size": 1, "preload_nchunks": 4},
    )
    for batch in (next(loader) for _ in range(12)):
        (ds,) = batch["leaves"]["primary"]
        x = batch["primary"][A.X]
        x = x.toarray() if sp.issparse(x) else np.asarray(x)
        assert x.shape[1] == len(VOCAB)
        rows = batch["rows"]["primary"] - (0 if ds == "a" else 12)
        np.testing.assert_array_equal(x, expected[ds].to_numpy()[rows])


def test_features_must_name_a_streamed_var_aligned_rep():
    with pytest.raises(ValueError, match="not one of its reps"):
        Stream("d", reps=A.X, group_by=(), features={A.layers["counts"]: VOCAB})
    with pytest.raises(ValueError, match="var-aligned"):
        Stream("d", reps=A.obsm["pca"], group_by=(), features={A.obsm["pca"]: VOCAB})
    with pytest.raises(ValueError, match="in_memory"):
        Stream("d", reps=A.X, group_by=(), features={A.X: VOCAB}, in_memory=True)
