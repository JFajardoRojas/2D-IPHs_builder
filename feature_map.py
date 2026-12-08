"""Map each feature index of the flattened 2D-histogram vector to (parameter, parameter value, distance).

Vector layout (see 2D_Histogram.py and mof_2d_features.py):
  Avg_Density has shape (n_d * n_y, 3) with columns [Q, eps, sigma]; rows follow
  itertools.product(distance_bins, parameter_bins), i.e. distance is the outer loop.
  mof_2d_features.flatten_avg_density turns it into the feature vector:
    layout "published" (default, order of the published data):
        [Q | eps | sigma], each channel parameter-outer / distance-inner
    layout "legacy" (Avg_Density.ravel(order="F"), repo before 2026-12-08):
        [Q | eps | sigma], each channel distance-outer / parameter-inner

Bin values are taken from the functions in 2D_Histogram.py so the map matches the code.
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load_histogram_module():
    spec = importlib.util.spec_from_file_location("hist2d", os.path.join(HERE, "2D_Histogram.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_map(distance_bin_step=1.0, double_distance_binning=False, layout="published"):
    h = load_histogram_module()
    step = distance_bin_step / 2.0 if double_distance_binning else distance_bin_step
    # Same call as in KDtreeAnalyzer (values list is irrelevant for bin centres)
    _, d_bins, _, _, _, _ = h.Data_digitized(valueslist=[0.0], step=step, _max=20, _min=0)
    n = len(h.eps_bin_means_manually_define)
    _, q_bins = h.Data_digitized_simple([0.0], start=-3, stop=3, num=n, string="charge")
    _, sig_bins = h.Data_digitized_simple([0.0], start=2, stop=4.5, num=n, string="sigma")
    eps_bins = h.eps_bin_means_manually_define

    rows = []
    fid = 0
    if layout not in ("published", "legacy"):
        raise ValueError(f"unknown layout {layout!r}")
    for name, ybins in (("q", q_bins), ("eps", eps_bins), ("sig", sig_bins)):
        if layout == "published":
            pairs = ((y, d) for y in ybins for d in d_bins)   # parameter outer, distance inner
        else:
            pairs = ((y, d) for d in d_bins for y in ybins)   # distance outer, parameter inner
        for y, d in pairs:
            rows.append((fid, name, float(y), float(d)))
            fid += 1
    return pd.DataFrame(rows, columns=["feature_id", "parameter", "parameter_value", "distance_value"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", default="feature_map.csv")
    p.add_argument("--distance-bin-step", type=float, default=1.0)
    p.add_argument("--double-distance-binning", action="store_true")
    p.add_argument("--layout", choices=("published", "legacy"), default="published")
    p.add_argument("--check-xyz", nargs="*", default=[],
                   help="Avg_all_xyz.npy files to cross-check the map against")
    a = p.parse_args()

    fmap = build_map(a.distance_bin_step, a.double_distance_binning, a.layout)

    for f in a.check_xyz:
        xyz = np.load(f)  # columns: d,Q,dens | d,eps,dens | d,sig,dens
        from mof_2d_features import flatten_avg_density
        d = flatten_avg_density(xyz[:, [0, 3, 6]], layout=a.layout)
        y = flatten_avg_density(xyz[:, [1, 4, 7]], layout=a.layout)
        assert len(d) == len(fmap), f"{f}: length {len(d)} != map {len(fmap)}"
        assert np.allclose(d, fmap.distance_value) and np.allclose(y, fmap.parameter_value), f"{f}: mismatch"
        print(f"check OK: {f}")

    fmap.to_csv(a.output, index=False, float_format="%.10g")
    print(f"Wrote {a.output} ({len(fmap)} features)")


if __name__ == "__main__":
    main()
