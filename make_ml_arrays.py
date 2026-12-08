#!/usr/bin/env python3
"""
Turn a 2D-histogram feature table (parquet or CSV: MOF_name + feature_0..feature_{N-1},
published layout) into NumPy arrays for a machine-learning model.

Outputs (OUT is --out-prefix):
  OUT_X.npy          float array, shape (n_mofs, n_kept_features), rows in OUT_names.csv order
  OUT_names.csv      MOF_name of each row (+ name_in_table if --strip-supercell matched it)
  OUT_columns.json   feature columns used, in order (the model's input schema)
  OUT_missing.csv    MOFs from --mof-list that were not found (only if any)
  OUT_ambiguous.csv  with --strip-supercell: names matching several supercell variants (only if any)

A model must always see the SAME columns in the SAME order it was trained on. So:

  # 1) once, when training: choose the columns from the training table and save them
  python make_ml_arrays.py --features train.parquet --out-prefix train \
      --zero-tol 0 --min-std 0.0
  #    -> train_columns.json (keep it with the model)

  # 2) every later prediction: reuse that list
  python make_ml_arrays.py --features MOF_2D_features_all.parquet --out-prefix new \
      --columns train_columns.json --mof-list mofs_to_predict.csv --strip-supercell

Without --columns and without pruning options all feature columns are kept.
Rows are streamed and X is written as a memory-mapped .npy, so the 1M-MOF table does not
need to fit in memory (1M x 4440 float32 is ~18 GB on disk). Load it with
np.load(OUT_X.npy, mmap_mode="r").
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SUPERCELL = re.compile(r"_\d+x\d+x\d+$")


def iter_batches(path: Path, columns, batch_rows: int):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(batch_size=batch_rows, columns=columns):
            yield b.to_pandas()
    else:
        yield from pd.read_csv(path, usecols=columns, chunksize=batch_rows)


def table_columns(path: Path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).schema_arrow.names
    return list(pd.read_csv(path, nrows=0).columns)


def fit_columns(path, feat_cols, mof_col, zero_tol, min_std, batch_rows):
    """Keep columns that are not all |x| <= zero_tol and whose std (ddof=1) >= min_std."""
    n, s, ss, amax = 0, 0.0, 0.0, 0.0
    for df in iter_batches(path, feat_cols, batch_rows):
        x = df[feat_cols].to_numpy(np.float64)
        n += len(x)
        s = s + x.sum(0)
        ss = ss + (x * x).sum(0)
        amax = np.maximum(amax, np.abs(x).max(0))
    if n < 2:
        sys.exit("need at least 2 rows to compute standard deviations")
    var = np.maximum(ss - s * s / n, 0) / (n - 1)
    keep = np.ones(len(feat_cols), bool)
    if zero_tol is not None:
        keep &= amax > zero_tol
    if min_std is not None:
        keep &= np.sqrt(var) >= min_std
    return [c for c, k in zip(feat_cols, keep) if k]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", type=Path, required=True, help="parquet or CSV feature table")
    p.add_argument("--out-prefix", type=Path, required=True)
    p.add_argument("--columns", type=Path, help="JSON list of feature columns to use (from a previous run)")
    p.add_argument("--zero-tol", type=float, help="drop columns whose |values| are all <= this")
    p.add_argument("--min-std", type=float, help="drop columns with std (ddof=1) below this")
    p.add_argument("--mof-list", type=Path, help="CSV with a MOF_name column: only these MOFs, in this order")
    p.add_argument("--strip-supercell", action="store_true",
                   help="match names without the _AxBxC supercell suffix (e.g. _1x1x1)")
    p.add_argument("--on-ambiguous", choices=("error", "smallest"), default="error",
                   help="with --strip-supercell, when a name matches several supercell variants: stop and "
                        "list them (default) or use the smallest supercell. Variant choice is not consistent "
                        "in the published data, so prefer full names.")
    p.add_argument("--mof-column", default="MOF_name")
    p.add_argument("--feature-prefix", default="feature_")
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--batch-rows", type=int, default=20000)
    a = p.parse_args()

    names = table_columns(a.features)
    feat_all = [c for c in names if c.startswith(a.feature_prefix)]
    if a.mof_column not in names or feat_all != [f"{a.feature_prefix}{i}" for i in range(len(feat_all))]:
        sys.exit(f"{a.features}: expected {a.mof_column} + {a.feature_prefix}0..N-1 in order")

    if a.columns:
        if a.zero_tol is not None or a.min_std is not None:
            sys.exit("give either --columns or pruning options, not both")
        cols = json.loads(a.columns.read_text())
        missing = [c for c in cols if c not in set(feat_all)]
        if missing:
            sys.exit(f"{len(missing)} columns of {a.columns} are not in the table, e.g. {missing[:3]}")
    elif a.zero_tol is not None or a.min_std is not None:
        cols = fit_columns(a.features, feat_all, a.mof_column, a.zero_tol, a.min_std, a.batch_rows)
    else:
        cols = feat_all
    print(f"[columns] {len(cols)} of {len(feat_all)} features")

    key = (lambda s: s.str.replace(SUPERCELL, "", regex=True)) if a.strip_supercell else (lambda s: s)

    # Pass 1: names in the table -> which rows to take and where they go
    table_names = pd.concat([df[a.mof_column] for df in iter_batches(a.features, [a.mof_column], a.batch_rows)],
                            ignore_index=True)
    table_keys = key(table_names)
    if a.mof_list:
        wanted = pd.read_csv(a.mof_list, usecols=[a.mof_column])[a.mof_column].astype(str)
        wanted = key(wanted).drop_duplicates().reset_index(drop=True)
        amb = table_keys.duplicated(keep=False) & table_keys.isin(wanted)
        if amb.any():
            rep = pd.DataFrame({a.mof_column: table_keys[amb].values, "candidate": table_names[amb].values})
            rep.sort_values([a.mof_column, "candidate"]).to_csv(f"{a.out_prefix}_ambiguous.csv", index=False)
            n_amb = rep[a.mof_column].nunique()
            if a.on_ambiguous == "error":
                sys.exit(f"{n_amb} requested names match several supercell variants -> {a.out_prefix}_ambiguous.csv. "
                         f"Give full names (with _AxBxC) for those, or pass --on-ambiguous smallest.")
            # keep, for each ambiguous name, the variant with the smallest supercell (a*b*c, then name)
            vol = table_names.str.extract(r"_(\d+)x(\d+)x(\d+)$").astype(float).fillna(1.0).prod(axis=1)
            order = pd.DataFrame({"k": table_keys, "v": vol, "n": table_names}).sort_values(["k", "v", "n"]).index
            table_keys = table_keys.loc[order]
            print(f"[warn] {n_amb} names had several supercell variants; smallest supercell used "
                  f"(list: {a.out_prefix}_ambiguous.csv)")
        first = pd.Series(table_keys.index.to_numpy(), index=table_keys.values)  # key -> row position
        first = first[~first.index.duplicated(keep="first")]
        found = wanted[wanted.isin(first.index)]
        miss = wanted[~wanted.isin(first.index)]
        src_rows = first.loc[found].to_numpy()
        out_names = pd.DataFrame({a.mof_column: found.values, "name_in_table": table_names.iloc[src_rows].values})
        if len(miss):
            miss.to_frame(a.mof_column).to_csv(f"{a.out_prefix}_missing.csv", index=False)
            print(f"[warn] {len(miss)} requested MOFs not found -> {a.out_prefix}_missing.csv")
    else:
        src_rows = np.arange(len(table_names))
        out_names = pd.DataFrame({a.mof_column: table_keys.values, "name_in_table": table_names.values})
    if not a.strip_supercell:
        out_names = out_names[[a.mof_column]]
    dest = np.full(len(table_names), -1, np.int64)
    dest[src_rows] = np.arange(len(src_rows))

    # Pass 2: stream features into a memory-mapped .npy
    X = np.lib.format.open_memmap(f"{a.out_prefix}_X.npy", mode="w+", dtype=a.dtype, shape=(len(src_rows), len(cols)))
    start = 0
    for df in iter_batches(a.features, cols, a.batch_rows):
        d = dest[start:start + len(df)]
        m = d >= 0
        if m.any():
            X[d[m]] = df[cols].to_numpy(a.dtype)[m]  # df[cols]: readers may return file order
        start += len(df)
    X.flush()

    out_names.to_csv(f"{a.out_prefix}_names.csv", index=False)
    Path(f"{a.out_prefix}_columns.json").write_text(json.dumps(cols))
    print(f"[done] {a.out_prefix}_X.npy {X.shape} {a.dtype}; {a.out_prefix}_names.csv; {a.out_prefix}_columns.json")


if __name__ == "__main__":
    main()
