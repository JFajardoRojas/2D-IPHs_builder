#!/usr/bin/env python3
"""
Merge per-folder outputs of run_dataset_folder.py.

  python merge_dataset_shards.py --out-dir RUN
      -> RUN/MOF_2D_features_all.parquet   (MOF_name + feature_*; sorted by MOF_name)
         RUN/MOF_index_all.csv             (status of every CIF)
         RUN/MOF_2D_features_all.manifest.json
  add --csv to also write MOF_2D_features_all.csv (very large: tens of GB for ~1M MOFs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--csv", action="store_true")
    a = p.parse_args()

    shards = sorted((a.out_dir / "features").glob("*.parquet"))
    idx = pd.concat([pd.read_csv(f) for f in sorted((a.out_dir / "index").glob("*.csv"))], ignore_index=True)
    idx.to_csv(a.out_dir / "MOF_index_all.csv", index=False)

    out = a.out_dir / "MOF_2D_features_all.parquet"
    writer, n_rows, cols = None, 0, None
    for s in shards:
        t = pq.read_table(s)
        if writer is None:
            cols = t.schema.names
            writer = pq.ParquetWriter(out, t.schema, compression="zstd")
        if t.schema.names != cols:
            raise ValueError(f"{s}: columns differ from first shard")
        writer.write_table(t)
        n_rows += t.num_rows
    if writer:
        writer.close()

    if a.csv:
        csv = a.out_dir / "MOF_2D_features_all.csv"
        first = True
        for s in shards:
            pd.read_parquet(s).to_csv(csv, mode="w" if first else "a", header=first, index=False)
            first = False

    feats = [c for c in cols if c != "MOF_name"] if cols else []
    man = {"mof_column": "MOF_name", "n_mofs": n_rows, "n_features": len(feats),
           "feature_columns": feats, "output": str(out.resolve()), "n_shards": len(shards)}
    (a.out_dir / "MOF_2D_features_all.manifest.json").write_text(json.dumps(man, indent=2))

    print(f"Shards: {len(shards)} | MOFs with features: {n_rows} x {len(feats)}")
    print(idx.status.value_counts().to_string())
    print(f"all-zero-charge structures: {int(idx.all_zero_charge.fillna(False).astype(bool).sum())}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
