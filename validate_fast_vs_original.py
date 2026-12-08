#!/usr/bin/env python3
"""
Compare fast_2d_histogram.compute_avg_density with the original 2D_Histogram.KDtreeAnalyzer.

The original is run unchanged except that its CIF reader gets the repaired text from
fast_2d_histogram._cif_text (adds a missing `data_` header, which ase otherwise rejects).

  python validate_fast_vs_original.py test_mofs/*.cif
  python validate_fast_vs_original.py --list cifs.txt --max-grid 200000 --workers 28
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

import fast_2d_histogram as fast


def _one(args):
    cif, max_grid = args
    warnings.simplefilter("ignore")
    h = fast.histogram_module()
    from ase.io import read as ase_read
    h.read = lambda path, **kw: ase_read(io.StringIO(fast._cif_text(path)), format="cif", **kw)
    try:
        if max_grid:
            L = fast.read_structure(cif)[0][:3]
            ng = int(np.prod([int(x) + 1 for x in L]))
            if ng > max_grid:
                return cif, "SKIP", np.nan, 0.0, 0.0
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            ref, _ = h.KDtreeAnalyzer(cif=cif, cutoff="min", grid_res=1, RadiusRatio=2.5, plot=False)
        t1 = time.time()
        new = fast.compute_avg_density(cif)
        t2 = time.time()
        diff = float(np.abs(new - ref).max()) if new.shape == ref.shape else np.inf
        return cif, ("OK" if diff == 0 else "DIFF"), diff, t1 - t0, t2 - t1
    except Exception as e:
        return cif, f"ERROR {type(e).__name__}: {e}", np.nan, 0.0, 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cifs", nargs="*")
    p.add_argument("--list", help="File with one CIF path per line")
    p.add_argument("--max-grid", type=int, default=None, help="Skip CIFs with more grid points (original is slow)")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()

    cifs = list(a.cifs)
    if a.list:
        cifs += [l.strip() for l in open(a.list) if l.strip()]
    counts = {}
    t_orig = t_fast = 0.0
    with Pool(a.workers) as pool:
        for cif, status, diff, to, tf in pool.imap_unordered(_one, [(c, a.max_grid) for c in cifs]):
            key = status.split()[0]
            counts[key] = counts.get(key, 0) + 1
            t_orig += to
            t_fast += tf
            print(f"{status} {os.path.basename(cif)} max|diff|={diff:.3g} orig={to:.1f}s fast={tf:.2f}s", flush=True)
    print(f"\nSUMMARY: {counts}; total orig={t_orig:.0f}s fast={t_fast:.1f}s "
          f"speedup={t_orig / max(t_fast, 1e-9):.0f}x")
    sys.exit(0 if set(counts) <= {"OK", "SKIP"} else 1)


if __name__ == "__main__":
    main()
