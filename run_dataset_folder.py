#!/usr/bin/env python3
"""
Compute the 2D-histogram representation for every CIF in one folder (one SLURM array task).

Writes, under --out-dir:
  features/<folder>.parquet   MOF_name + feature_0..feature_{F-1}  (Avg_Density flattened by
                              mof_2d_features.flatten_avg_density: published order by default,
                              same as feature_map.csv; --layout legacy for the pre-2026-12-08 order)
  index/<folder>.csv          per-CIF status: MOF_name, folder, status, error, n_atoms, n_grid,
                              all_zero_charge, seconds

A folder whose parquet already exists is skipped unless --overwrite.

  python run_dataset_folder.py --cif-dir /path/1M_MOFs_7 --out-dir RUN --workers 24
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import fast_2d_histogram as fast
from mof_2d_features import LAYOUTS, flatten_avg_density

LAYOUT = "published"  # feature order; set in each worker by _set_layout (from --layout)


def _set_layout(layout: str):
    global LAYOUT
    LAYOUT = layout


def _work(cif: str):
    warnings.simplefilter("ignore")
    t0 = time.time()
    name = Path(cif).name[:-4] if cif.lower().endswith(".cif") else Path(cif).name
    rec = {"MOF_name": name, "status": "ok", "error": "", "n_atoms": -1, "n_grid": -1,
           "all_zero_charge": None,
           "n_replayed": 0, "original_would_fail": False}
    vec = None
    try:
        cellpar, _, charges, _, frac, _ = fast.read_structure(cif)
        rec["n_atoms"] = int(len(frac))
        rec["n_grid"] = int(np.prod([int(x) + 1 for x in cellpar[:3]]))
        rec["all_zero_charge"] = bool(np.all(charges == 0))
        info = {}
        dens = fast.compute_avg_density(cif, info=info)
        rec["n_replayed"] = info.get("n_replayed", 0)
        rec["original_would_fail"] = info.get("n_original_would_fail", 0) > 0
        vec = flatten_avg_density(dens, layout=LAYOUT)
    except Exception as e:
        rec["status"] = "failed"
        rec["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:500]
        if os.environ.get("DEBUG_2DH"):
            traceback.print_exc()
    rec["seconds"] = round(time.time() - t0, 3)
    return rec, vec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cif-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", 1)))
    p.add_argument("--limit", type=int, default=None, help="Only the first N CIFs (testing)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--layout", choices=LAYOUTS, default="published",
                   help="Feature order (default: order of the published dataset)")
    a = p.parse_args()

    folder = a.cif_dir.name
    feat_dir, idx_dir = a.out_dir / "features", a.out_dir / "index"
    feat_dir.mkdir(parents=True, exist_ok=True)
    idx_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = feat_dir / f"{folder}.parquet"
    out_index = idx_dir / f"{folder}.csv"
    if out_parquet.exists() and not a.overwrite:
        print(f"[skip] {out_parquet} exists")
        return

    cifs = sorted(str(c) for c in a.cif_dir.glob("*.cif"))
    if a.limit:
        cifs = cifs[: a.limit]
    if not cifs:
        sys.exit(f"No CIFs in {a.cif_dir}")
    print(f"[start] {folder}: {len(cifs)} CIFs, {a.workers} workers", flush=True)

    t0 = time.time()
    recs, names, vecs = [], [], []
    with Pool(a.workers, maxtasksperchild=500, initializer=_set_layout, initargs=(a.layout,)) as pool:
        for i, (rec, vec) in enumerate(pool.imap_unordered(_work, cifs, chunksize=4), 1):
            rec["folder"] = folder
            recs.append(rec)
            if vec is not None:
                names.append(rec["MOF_name"])
                vecs.append(vec)
            if i % 1000 == 0:
                print(f"  {i}/{len(cifs)}  {time.time() - t0:.0f}s", flush=True)

    order = np.argsort(names)
    mat = np.stack([vecs[i] for i in order]) if vecs else np.empty((0, 0))
    df = pd.DataFrame(mat, columns=[f"feature_{j}" for j in range(mat.shape[1])])
    df.insert(0, "MOF_name", [names[i] for i in order])
    tmp = out_parquet.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")

    idx = pd.DataFrame(recs)[["MOF_name", "folder", "status", "error", "n_atoms", "n_grid",
                              "all_zero_charge", "n_replayed", "original_would_fail",
                              "seconds"]].sort_values("MOF_name")
    idx.to_csv(out_index, index=False)
    os.replace(tmp, out_parquet)  # parquet appears last: its presence marks the folder done
    n_fail = int((idx.status != "ok").sum())
    print(f"[done] {folder}: {len(df)} ok, {n_fail} failed, {time.time() - t0:.0f}s -> {out_parquet}")


if __name__ == "__main__":
    main()
