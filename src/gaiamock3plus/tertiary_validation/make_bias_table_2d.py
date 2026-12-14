"""Build data/tertiary_centroid_bias_2d.npz: the AL centroid shift per transit of a target with G < 13 (2D windows, DR4 g_class 0/1) when a
fainter star lies at AL offset s and AC offset z, from the window-level model gaiamock_window (one-star 2D fit with free AL, AC position and
flux to a noise-free window; ASSUMED separable PSF, colourless LSF 'diffraction' or 'gauss').
Per transit: mean of AF1 (18 x 6 samples of 1 x 2 pixels) and 8 AF2-9 CCDs (18 x 12 pixels) with equal weight (gaiamock_window.transit_centroid).
Each node is the mean over 4 AL x 4 AC sub-pixel phases (symmetric sets, so the table is exactly antisymmetric in s and symmetric in z).
Grid: s >= 0 (127 nodes to 2500 mas, 4 mas steps below 300 mas; the pull at -s is minus the pull at s), z >= 0 (36 nodes to 3000 mas),
f = 0.002-1 (28 nodes: 16 log nodes to 0.4, then steps of 0.05). Earlier grids were too coarse: 14 log flux nodes misinterpolated by up to
2 mas where near-equal pairs enter the two-solution regime; 90 s nodes and 10 log flux nodes below 0.4 by up to 0.33 mas near the pull peak.
   python tertiary_validation/make_bias_table_2d.py [--test]     (~45 min per LSF, < 0.3 GB; --test: 3 x 3 x 3 nodes)"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from gaiamock3plus import gaiamock_window as gw

S = np.unique(np.concatenate([np.arange(0, 300, 4.0), np.arange(300, 400, 8.0), np.arange(400, 1000, 25.0), np.arange(1000, 2500.1, 100.0)]))
Z = np.unique(np.concatenate([np.arange(0, 1300, 50.0), np.arange(1300, 2000.1, 100.0), [2500.0, 3000.0]]))
F = np.concatenate([np.geomspace(0.002, 0.4, 16), np.linspace(0.45, 1.0, 12)])   # dense for near-equal pairs: there the pull changes fast with f (two-solution regime)
AL_PHASES = np.array([-3, -1, 1, 3]) * gw.GAIA_AL_PIXEL_MAS / 8
N_AF29 = 8
CHUNK = 1500


def ccd_pull(s, z, f, ccd, lsf):
    """AL pull for nodes (s, z, f) (1D arrays) in one CCD type, mean over the 4 x 4 phases."""
    spec = gw.window_spec(0, ccd)
    width = spec['ac_bin'] * gw.AC_PIXEL_MAS
    ac_phases = np.array([-3, -1, 1, 3]) * width / 8
    out = np.zeros(len(s))
    for pa in AL_PHASES:
        for pc in ac_phases:
            out += gw.window_centroid_2d(s, z, f, spec['n_al'], spec['n_ac'], spec['ac_bin'], (lsf, None, 'cubic'), pa, pc, start='smooth', tol_mas=1e-6)[0]
    return out / (len(AL_PHASES) * len(ac_phases))


def build(lsf, s_grid, z_grid, f_grid):
    ss, zz, ff = (a.ravel() for a in np.meshgrid(s_grid, z_grid, f_grid, indexing='ij'))
    table = np.zeros(len(ss))
    t0 = time.time()
    for i in range(0, len(ss), CHUNK):
        sl = slice(i, i + CHUNK)
        table[sl] = (ccd_pull(ss[sl], zz[sl], ff[sl], 'AF1', lsf) + N_AF29 * ccd_pull(ss[sl], zz[sl], ff[sl], 'AF2-9', lsf)) / (1 + N_AF29)
        print(f'{lsf}: {min(i + CHUNK, len(ss))} / {len(ss)} nodes, {time.time() - t0:.0f} s', flush=True)
    return table.reshape(len(s_grid), len(z_grid), len(f_grid))


if __name__ == '__main__':
    test = '--test' in sys.argv
    s_grid, z_grid, f_grid = (S[[0, 10, 40]], Z[[0, 6, 20]], F[[0, 7, 13]]) if test else (S, Z, F)
    out = {lsf: build(lsf, s_grid, z_grid, f_grid).astype(np.float32) for lsf in gw.LSF_KINDS}
    path = os.path.join(ROOT, 'data', 'tertiary_centroid_bias_2d_test.npz' if test else 'tertiary_centroid_bias_2d.npz')
    np.savez_compressed(path, s_mas=s_grid, ac_mas=z_grid, flux_ratio=f_grid, **{f'{k}_2d': v for k, v in out.items()},
                        note='AL centroid shift [mas] per transit (AF1 + 8 AF2-9) for 2D windows (G < 13), from gaiamock_window; '
                             'see tertiary_validation/make_bias_table_2d.py and gaiamock_tertiary.centroid_bias(window="2d")')
    print('saved', path, os.path.getsize(path), 'bytes')
