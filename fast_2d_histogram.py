#!/usr/bin/env python3
"""
Vectorized re-implementation of the 2D-histogram MOF representation in 2D_Histogram.py.

It computes the same `Avg_Density` array (shape (n_d * n_y, 3), columns [Q, eps, sigma])
as `2D_Histogram.KDtreeAnalyzer`, but replaces the per-grid-point Python loop with
array operations, which makes it orders of magnitude faster on large cells.

Semantics reproduced from 2D_Histogram.py
-----------------------------------------
* Grid: same points and order as `grid_creation` (l outer, n inner; frac = l*g/a, ...).
* Nearest atom of each grid point: the atom minimizing the distance used there,
  `get_distance_perodic_cartesian`: per-axis fractional wrap (shift +1 if delta > 0.5,
  -1 if delta < -0.5), then Cartesian norm. The KD-tree search in KDtreeAnalyzer only
  narrows the candidates for this argmin; it does not change it.
* Binning: distance via `Data_digitized` (0..20 Å, `distance_bin_step`, values beyond the
  last edge go in the last bin); charge/sigma via nearest of `np.linspace` bins;
  epsilon via nearest of `eps_bin_means_manually_define`; density = count / n_grid.
  Bin values and LJ parameters come from 2D_Histogram.py itself.

Validate with validate_fast_vs_original.py before trusting results on a new dataset.
"""
from __future__ import annotations

import importlib.util
import os
import warnings
from pathlib import Path

import numpy as np
from ase.io import read
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
_H = None


def histogram_module():
    """Load 2D_Histogram.py once (bin definitions and LJ parameters live there)."""
    global _H
    if _H is None:
        import sys
        if str(_HERE) not in sys.path:
            sys.path.insert(0, str(_HERE))  # for PerodicKDtree_NAMD import
        spec = importlib.util.spec_from_file_location("histogram_2d_impl", _HERE / "2D_Histogram.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _H = mod
    return _H


def _grid_fractional(cell_lengths, grid_res):
    a, b, c = cell_lengths
    g = float(grid_res)
    na, nb, nc = int(a / g) + 1, int(b / g) + 1, int(c / g) + 1
    fa = (np.arange(na) * g) / a
    fb = (np.arange(nb) * g) / b
    fc = (np.arange(nc) * g) / c
    A, B, C = np.meshgrid(fa, fb, fc, indexing="ij")
    return np.column_stack((A.ravel(), B.ravel(), C.ravel()))


def _wrap_distance(points_f, atoms_f, unit_cell):
    """Distance of get_distance_perodic_cartesian, broadcast over leading dims.

    points_f: (..., 3), atoms_f: (..., 3) fractional.
    """
    delta = points_f - atoms_f
    shift = np.where(delta > 0.5, 1.0, np.where(delta < -0.5, -1.0, 0.0))
    fd = points_f - (atoms_f + shift)
    cart = fd @ unit_cell  # == np.dot(unit_cell.T, fd) per point
    return (cart[..., 0] ** 2 + cart[..., 1] ** 2 + cart[..., 2] ** 2) ** 0.5


def nearest_atoms(grid_f, atoms_f, unit_cell, k=16, chunk=200_000):
    """Index and distance of the nearest atom (wrap-distance metric) for each grid point."""
    n_atoms = len(atoms_f)
    shifts = np.array([[i, j, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)], float)
    img_f = (atoms_f[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    img_atom = np.tile(np.arange(n_atoms), len(shifts))
    tree = cKDTree(img_f @ unit_cell)
    k = min(k, len(img_f))

    idx_out = np.empty(len(grid_f), dtype=np.int64)
    d_out = np.empty(len(grid_f))
    for s in range(0, len(grid_f), chunk):
        gf = grid_f[s:s + chunk]
        gc = gf @ unit_cell
        dk, ik = tree.query(gc, k=k)
        if k == 1:
            dk, ik = dk[:, None], ik[:, None]
        cand = img_atom[ik]  # (m, k) atom ids of the k nearest images
        # Upper bound U: wrap distance of the closest image's atom.
        U = _wrap_distance(gf, atoms_f[cand[:, 0]], unit_cell)
        dw = _wrap_distance(gf[:, None, :], atoms_f[cand], unit_cell)  # (m, k)
        am = np.argmin(dw, axis=1)
        best = cand[np.arange(len(gf)), am]
        bestd = dw[np.arange(len(gf)), am]
        # Exact only if every image within U is among the k found (k-th image farther than U).
        bad = np.nonzero(dk[:, -1] <= U * (1 + 1e-9) + 1e-9)[0]
        for i in bad:  # rare: brute force over all atoms
            dall = _wrap_distance(gf[i][None, :], atoms_f, unit_cell)
            j = int(np.argmin(dall))
            best[i], bestd[i] = j, dall[j]
        idx_out[s:s + len(gf)] = best
        d_out[s:s + len(gf)] = bestd
    return idx_out, d_out


def _cif_text(cif):
    """CIF contents, with a missing `data_` header repaired.

    Many tobacco/LAMMPS-generated CIFs start with a free-text line ("geometry optimzed in
    LAMMPS") instead of `data_<name>`, which ase rejects. That first line is replaced by
    `data_<file stem>` in memory; the file on disk is not touched.
    """
    with open(cif, "r", encoding="latin1") as fh:
        lines = fh.read().split("\n")
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if not s.lower().startswith("data_"):
            if s.startswith("_") or s.lower().startswith("loop_"):
                lines.insert(i, f"data_{Path(cif).stem}")
            else:
                lines[i] = f"data_{Path(cif).stem}"
        break
    return "\n".join(lines)


def _read_full(cif):
    import io
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = read(io.StringIO(_cif_text(cif)), format="cif", store_tags=True)
    structure.set_pbc(np.array([True, True, True]))
    return (structure.cell.cellpar(), structure.get_cell().array,
            np.asarray(structure.info["_atom_site_charge"], float),
            structure.get_chemical_symbols(), structure.get_scaled_positions(wrap=True),
            structure.get_positions(wrap=False))


def read_structure(cif, fast_p1=True):
    """(cellpar, cell matrix, charges, symbols, wrapped fractional coords, Cartesian positions),
    as ase.io.read gives them.

    For P1 CIFs, ase's `crystal()` only applies the identity operation and removes duplicate
    sites, but its duplicate check is O(N^2) and dominates runtime. The fast path builds the
    structure from ase's own CIF parser and falls back to ase.io.read for anything else
    (non-P1, or near-duplicate sites that crystal() would merge).
    """
    if not fast_p1:
        return _read_full(cif)
    from ase.io.cif import parse_cif
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import io
        blocks = [b for b in parse_cif(io.StringIO(_cif_text(cif))) if b.has_structure()]
        if len(blocks) != 1:
            return _read_full(cif)
        block = blocks[0]
        sg = block.get_spacegroup(True)
        if sg.no != 1 or len(sg.get_rotations()) != 1 or np.any(sg.translations):
            return _read_full(cif)
        atoms = block.get_unsymmetrized_structure()
    if "_atom_site_charge" not in block:
        raise KeyError("_atom_site_charge")
    # Same float operations as crystal() for the identity op: basis -> (p + 0) % 1 -> Atoms -> scaled.
    from ase import Atoms
    sites = (atoms.get_scaled_positions() + 0.0) % 1.0
    atoms = Atoms(atoms.get_chemical_symbols(), scaled_positions=sites, cell=atoms.cell, pbc=True)
    frac = atoms.get_scaled_positions(wrap=True)
    # Duplicate sites (crystal() symprec = 1e-3 in fractional coords) -> defer to ase.
    if len(frac) > 1:
        t = cKDTree(frac, boxsize=1.0 + 1e-12)
        if t.query_pairs(2e-3, output_type="ndarray").size:
            return _read_full(cif)
    return (atoms.cell.cellpar(), atoms.get_cell().array,
            np.asarray(block["_atom_site_charge"], float),
            atoms.get_chemical_symbols(), frac, atoms.get_positions(wrap=False))


def replay_original_search(points_idx, grid_f, atoms_f, unit_cell, cellpar, positions_cart,
                           RadiusRatio=2.5, cutoff="min"):
    """Nearest atom exactly as KDtreeAnalyzer's per-point loop picks it, for selected points.

    In KDtreeAnalyzer the MDAnalysis tree is built with `cutoff` (half the shortest cell length)
    and then queried with a larger radius; its periodic images are not rebuilt, so for grid
    points whose nearest atom is farther than `cutoff` it can miss that atom and return a
    farther one. Those are the only points where KDtreeAnalyzer differs from the plain argmin,
    so compute_avg_density replays its search for them here.
    """
    import math
    from MDAnalysis.lib.pkdtree import PeriodicKDTree
    h = histogram_module()
    from PerodicKDtree_NAMD import PeriodicCKDTree

    _max = round(max(cellpar[0:3]) / 2, 2)
    _min = round(min(cellpar[0:3]) / 2, 2)
    c0 = _max if cutoff == "max" else _min if cutoff == "min" else cutoff
    tree_namd = PeriodicCKDTree(bounds=np.array([1, 1, 1]), data=atoms_f, leafsize=1)
    tree_mda = PeriodicKDTree(box=np.array(cellpar).astype("float32"), leafsize=1)
    tree_mda.set_coords(coords=positions_cart, cutoff=c0)

    idx = np.empty(len(points_idx), dtype=np.int64)
    dist = np.empty(len(points_idx))
    no_neighbor = np.zeros(len(points_idx), dtype=bool)
    n_atoms = len(atoms_f)
    for n, c in enumerate(points_idx):
        point = grid_f[c]
        _, ind_namd = tree_namd.query(x=point, k=1, eps=0, p=3)
        if ind_namd >= n_atoms:
            # NAMD tree found no neighbour: KDtreeAnalyzer raises IndexError here.
            no_neighbor[n] = True
            continue
        d_namd = h.get_distance_perodic_cartesian(point, atoms_f[ind_namd].copy(), unit_cell)
        r_search = math.ceil(d_namd * RadiusRatio)
        tree_mda.cutoff = r_search
        inds = tree_mda.search(centers=np.dot(np.transpose(unit_cell), point), radius=r_search)
        cand = np.asarray(inds, dtype=np.int64) if len(inds) != 0 else np.arange(n_atoms)
        # min_d_ind_Brut / BrutalSearch, vectorized: first minimum in candidate order.
        ds = _wrap_distance(point[None, :], atoms_f[cand], unit_cell)
        j = int(np.argmin(ds))
        idx[n], dist[n] = cand[j], ds[j]
    return idx, dist, no_neighbor


def _nearest_bin(values, bins):
    """Index of the closest bin, first on ties (same rule as Data_digitized_simple/eps)."""
    bins = np.asarray(bins, float)
    return np.argmin(np.abs(bins[None, :] - np.asarray(values, float)[:, None]), axis=1)


def compute_avg_density(cif, grid_res=1.0, distance_bin_step=1.0, double_distance_binning=False,
                        fast_p1=True, match_original=True, info=None):
    """Return Avg_Density (n_d * n_y, 3) for one CIF, identical in layout to 2D_Histogram.main."""
    h = histogram_module()
    step = float(distance_bin_step) / (2.0 if double_distance_binning else 1.0)
    if step <= 0:
        raise ValueError(f"distance_bin_step must be > 0, got {distance_bin_step}")

    cell, unit_cell, charges, symbols, atoms_f, positions = read_structure(cif, fast_p1=fast_p1)

    grid_f = _grid_fractional(cell[:3], grid_res)
    n_grid = len(grid_f)
    atom_idx, min_d = nearest_atoms(grid_f, atoms_f, unit_cell)
    if match_original:
        # Points whose nearest atom lies beyond the MDA tree cutoff: replay the original search.
        c0 = round(min(cell[0:3]) / 2, 2)
        far = np.nonzero(min_d >= c0 * (1 - 1e-9))[0]
        if len(far):
            r_idx, r_d, no_nb = replay_original_search(far, grid_f, atoms_f, unit_cell, cell, positions)
            keep = far[~no_nb]  # where the original has no answer, keep the true nearest atom
            atom_idx[keep], min_d[keep] = r_idx[~no_nb], r_d[~no_nb]
            if info is not None:
                info["n_replayed"] = int(len(far))
                info["n_original_would_fail"] = int(no_nb.sum())

    # Distance bins (same edges / means as Data_digitized with _min=0, _max=20)
    d_slice = np.arange(0, 20 + step, step)
    n_d = len(d_slice) - 1
    d_lab = np.digitize(min_d, d_slice)
    d_bin = np.minimum(d_lab, n_d) - 1

    # Per-atom parameter bins, then mapped to grid points via their nearest atom
    eps_bins = h.eps_bin_means_manually_define
    n_y = len(eps_bins)
    try:
        lj = np.array([h.LJParameters[s] for s in symbols], float)
    except KeyError as e:
        raise KeyError(f"No LJ parameters for element {e}") from None
    q_bin_atom = _nearest_bin(charges, np.linspace(-3, 3, n_y))
    eps_bin_atom = _nearest_bin(lj[:, 0], eps_bins)
    sig_bin_atom = _nearest_bin(lj[:, 1], np.linspace(2, 4.5, n_y))

    out = np.empty((n_d * n_y, 3))
    for col, ybin_atom in enumerate((q_bin_atom, eps_bin_atom, sig_bin_atom)):
        flat = d_bin * n_y + ybin_atom[atom_idx]
        out[:, col] = np.bincount(flat, minlength=n_d * n_y) / n_grid
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Compute Avg_Density for one CIF (vectorized).")
    p.add_argument("cif")
    p.add_argument("--out", default=None, help="Save to this .npy path")
    a = p.parse_args()
    arr = compute_avg_density(a.cif)
    print(arr.shape, arr.sum(0))
    if a.out:
        np.save(a.out, arr)
