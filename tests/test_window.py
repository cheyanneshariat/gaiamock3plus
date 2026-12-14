"""Fast tests of gaiamock_window, the window-level forward model (about 5 s). Noise-free simulation only.
   python -m pytest -q tests/test_window.py
The full-grid regression (all 4 x 12348 table nodes) runs with GAIAMOCK_SLOW_TESTS=1 (about 15 s more); its record is in
work/06_window_model/out/regression_summary.txt (outside the repo)."""
import os, sys
import numpy as np
import pytest
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src', 'gaiamock3plus')
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tertiary_validation')]
from gaiamock3plus import gaiamock_window as gw
from gaiamock3plus import gaiamock_tertiary as gt
import bias_calibration as bc

TABLE = np.load(os.path.join(ROOT, 'data', 'tertiary_centroid_bias.npz'))
TABLES = ('diffraction_18', 'diffraction_12', 'gauss_18', 'gauss_12')
GATE_MAS = 1e-3
# The only table nodes over the gate (diffraction LSF, 18 samples): s = +-116 mas, f = 0.0632. There the table's scipy fit stopped early
# (ftol) in one of the 8 phases; test_table_exception_is_a_table_convergence_error checks this.
EXCEPTION = ('diffraction_18', 116.0, 0.0632)


def _table_diff(key, s_stride=1):
    kind, n = key.split('_')
    s_grid, f_grid = np.meshgrid(TABLE['s_mas'][::s_stride], TABLE['flux_ratio'], indexing='ij')
    shift, _ = gw.window_centroid_al(s_grid.ravel(), f_grid.ravel(), int(n), kind)
    return s_grid, f_grid, shift.reshape(s_grid.shape) - TABLE[key][::s_stride]


def _is_exception(key, s, f):
    return key == EXCEPTION[0] and np.isclose(abs(s), EXCEPTION[1]) and np.isclose(f, EXCEPTION[2], rtol=1e-3)


def _cost(s, f, n, kind, phase, position):
    """Poisson-weighted cost of a one-star fit at a given position, with the best flux (the objective of both fits)."""
    centres, d = gw.scene_window(np.array([[s]]), np.array([[f]]), n, kind, np.array([phase]))
    m = gw.pixel_profile(centres[0], position, kind)
    w = 1.0 / np.maximum(d[0], 1e-6)
    a = np.sum(w * m * d[0]) / np.sum(w * m * m)
    return np.sum(w * (a * m - d[0]) ** 2)


def test_lsf_is_the_table_lsf():
    for kind in gw.LSF_KINDS:
        x, c = gw.lsf_cumulative(kind)
        assert np.array_equal(c, gt.lsf_cumulative(kind)[1])
        assert np.max(np.abs(c - bc.lsf_table(kind)[1])) < 1e-13


def test_window_samples_match_gaiamock_tertiary():
    for s, f, n, ph in ((150.0, 0.3, 18, 0.0), (-420.0, 0.05, 12, 11.0)):
        centres, d = gw.scene_window(s, f, n, 'diffraction', ph)
        c_ref, d_ref = gt.window_samples(s, f, n, 'diffraction', ph)
        assert centres.shape == (n,) and np.allclose(centres, c_ref, atol=1e-12) and np.allclose(d, d_ref, atol=1e-15)


def test_derivative_is_exact_slope_of_interpolated_profile():
    centres = gw.sample_centres(18, 3.3)
    p = np.array(17.25)
    _, dm = gw.pixel_profile(centres, p, 'diffraction', derivative=True)
    h = 1e-4                       # inside one interpolation segment (sample edges are > 1e-3 mas from a knot here)
    numeric = (gw.pixel_profile(centres, p + h, 'diffraction') - gw.pixel_profile(centres, p, 'diffraction')) / h
    assert np.allclose(dm, numeric, atol=1e-9)


def test_single_phase_matches_table_recipe():
    """One window, one phase: the window model equals tertiary_validation/bias_calibration.centroid_shift (the code that built the table)."""
    rng = np.random.default_rng(11)
    for kind in gw.LSF_KINDS:
        xt, ct = bc.lsf_table(kind)
        for _ in range(60):
            s, f, ph, n = rng.uniform(-1500, 1500), 10 ** rng.uniform(-2.7, 0), rng.uniform(-29, 29), int(rng.choice([12, 18]))
            assert abs(gw.window_centroid_al(s, f, n, kind, ph)[0][0] - bc.centroid_shift(s, f, n, ph, xt, ct)) < GATE_MAS


def test_reproduces_pull_tables():
    """Every 4th s node and all f nodes of all four tables: |model - table| < 1e-3 mas (full grid: GAIAMOCK_SLOW_TESTS=1)."""
    for key in TABLES:
        s_grid, f_grid, diff = _table_diff(key, s_stride=4)
        ok = (np.abs(diff) < GATE_MAS) | np.vectorize(_is_exception)(key, s_grid, f_grid)
        assert ok.all(), (key, s_grid[~ok], f_grid[~ok], diff[~ok])


@pytest.mark.skipif(not os.environ.get('GAIAMOCK_SLOW_TESTS'), reason='full grid: set GAIAMOCK_SLOW_TESTS=1')
def test_reproduces_pull_tables_full_grid():
    for key in TABLES:
        s_grid, f_grid, diff = _table_diff(key)
        exception = np.vectorize(_is_exception)(key, s_grid, f_grid)
        assert np.all(np.abs(diff[~exception]) < GATE_MAS), key
        assert np.all(np.abs(diff[exception]) < 4e-3), key


def test_table_exception_is_a_table_convergence_error():
    """At the two nodes over the gate, the window model and the table recipe differ in one phase only, and there the window model has
    the lower cost: the table value is the less converged one."""
    key, s0, f0 = EXCEPTION
    f = TABLE['flux_ratio'][np.argmin(np.abs(TABLE['flux_ratio'] - f0))]
    xt, ct = bc.lsf_table('diffraction')
    for s in (-s0, s0):
        n_differ = 0
        for ph in gw.TABLE_PHASES_MAS:
            new = gw.window_centroid_al(s, f, 18, 'diffraction', ph)[0][0]
            ref = bc.centroid_shift(s, f, 18, ph, xt, ct)
            if abs(new - ref) > 1e-4:
                n_differ += 1
                assert _cost(s, f, 18, 'diffraction', ph, new) < _cost(s, f, 18, 'diffraction', ph, ref)
        assert n_differ == 1


def test_faint_close_neighbour_gives_photocentre_shift():
    s = np.array([-20.0, -5.0, 5.0, 20.0])
    f = 0.01
    shift, _ = gw.window_centroid_al(s, f, 18)
    assert np.allclose(shift, f / (1 + f) * s, rtol=0.02)


def test_antisymmetry_with_mirrored_phase():
    """Mirroring the scene (s -> -s) and the sample grid (phase -> -phase) mirrors the fit, because the LSF is symmetric."""
    rng = np.random.default_rng(3)
    s, f, ph = rng.uniform(-1200, 1200, 200), 10 ** rng.uniform(-2.5, 0, 200), rng.uniform(-29, 29, 200)
    for kind in gw.LSF_KINDS:
        a, _ = gw.window_centroid_al(s, f, 18, kind, ph)
        b, _ = gw.window_centroid_al(-s, f, 18, kind, -ph)
        assert np.max(np.abs(a + b)) < 1e-5


def test_no_neighbour_light_gives_no_shift():
    """Zero flux, or a neighbour whose light cannot reach the window (|s| > 4000 mas LSF grid + half window), gives shift 0 and flux 1."""
    for kind in gw.LSF_KINDS:
        for s, f in ((300.0, 0.0), (4600.0, 0.5), (-5000.0, 1.0)):
            shift, flux = gw.window_centroid_al(s, f, 18, kind)
            assert abs(shift[0]) < 1e-12 and abs(flux[0] - 1) < 1e-9
    shift, flux = gw.window_centroid_al(0.0, 0.4, 12)             # coincident neighbour: no shift, flux adds
    assert abs(shift[0]) < 1e-12 and abs(flux[0] - 1.4) < 1e-9


def test_extra_zero_flux_neighbour_changes_nothing():
    rng = np.random.default_rng(5)
    s, f = rng.uniform(-800, 800, 50), 10 ** rng.uniform(-2, 0, 50)
    one, _ = gw.window_centroid_al(s, f, 18)
    two, _ = gw.window_centroid_al(np.c_[s, np.full(50, 250.0)], np.c_[f, np.zeros(50)], 18)
    assert np.array_equal(one, two)


def test_scene_uses_gaiamock_scan_convention():
    psi = np.linspace(0, 2 * np.pi, 37)
    scene = dict(dra=[120.0], ddec=[-80.0], flux_ratio=[0.2])
    shift, _ = gw.window_centroid(scene, psi)
    ac = gw.across_scan_offsets(psi, [120.0], [-80.0])[:, 0]
    ref, _ = gw.window_centroid_al(gt.along_scan_separation(psi, 120.0, -80.0), 0.2 * gw.relative_ac_flux(ac))
    assert np.array_equal(shift, ref)
    moving = dict(dra=np.full((37, 1), 120.0), ddec=np.full((37, 1), -80.0), flux_ratio=[0.2])   # per-transit offsets
    assert np.array_equal(gw.window_centroid(moving, psi)[0], shift)


def test_input_shapes():
    assert gw.window_centroid_al(np.zeros(5) + 50, np.full(5, 0.1))[0].shape == (5,)
    assert gw.window_centroid_al(np.zeros((5, 3)) + 50, [0.1, 0.0, 0.2])[0].shape == (5,)
    with pytest.raises(ValueError):
        gw.window_centroid_al(np.zeros(5), np.zeros((5, 2)))
    with pytest.raises(ValueError):
        gw.lsf_cumulative('moffat')


# ---------------------------------------------------------------------------------------------------------------- step 2: several neighbours
def test_neighbour_order_does_not_matter():
    rng = np.random.default_rng(8)
    s, f = rng.uniform(-500, 500, (30, 3)), rng.uniform(0.05, 1, (30, 3))
    a, _ = gw.window_centroid_al(s, f, 18)
    b, _ = gw.window_centroid_al(s[:, ::-1], f[:, ::-1], 18)
    assert np.allclose(a, b, atol=1e-9)


def test_symmetric_neighbours_cancel():
    s = np.linspace(-700, 700, 141)
    pair, flux = np.c_[s, -s], np.array([0.3, 0.3])
    assert np.max(np.abs(gw.window_centroid_al(pair, flux, 18, 'diffraction', 0.0)[0])) < 1e-9   # symmetric sample grid: exact
    assert np.max(np.abs(gw.window_centroid_al(pair, flux, 18)[0])) < 2e-3                       # 8 table phases are not symmetric


def test_blended_pulls_do_not_add():
    """Two f = 0.3 neighbours in the window core (s = 40 and -120 mas): the shift differs from the sum of the single shifts by > 1 mas (2.06).
    Far apart (one in the core, one at 1500 mas) the pulls add within 0.01 mas."""
    def exact_and_sum(s1, s2):
        both, _ = gw.window_centroid_al(np.array([[s1, s2]]), np.array([0.3, 0.3]), 18)
        single, _ = gw.window_centroid_al(np.array([s1, s2]), 0.3, 18)
        return both[0], single.sum()
    both, total = exact_and_sum(40.0, -120.0)
    assert abs(both - total) > 1.0
    both, total = exact_and_sum(60.0, 1500.0)
    assert abs(both - total) < 0.01


def test_across_scan_geometry():
    psi = np.linspace(0, 2 * np.pi, 25)
    s = gw.along_scan_offsets(psi, [300.0], [-400.0])
    ac = gw.across_scan_offsets(psi, [300.0], [-400.0])
    assert np.allclose(s ** 2 + ac ** 2, 500.0 ** 2)
    far = dict(dra=[0.0], ddec=[2500.0], flux_ratio=[1.0])          # at psi = pi/2: AL offset 0, 2500 mas across scan
    assert abs(gw.window_centroid(far, np.array([np.pi / 2]))[0][0]) < 1e-12


def test_selection_rule_limits():
    """Faint close neighbour (f = 1e-3 at 100 mas) kept; Delta G = 12.5 at 100 mas dropped. A bright star 2600 mas away is kept: through the
    AC wings of the ASSUMED diffraction profile it still pulls up to 0.3 mas. Even at 6000 mas the diffraction bound is 0.05 mas, while the
    Gaussian AC profile (no wings) gives 0: the selection of distant bright stars depends on the unknown AC wings."""
    keep, pull = gw.select_neighbours([100.0, 0.0, 100.0, 1000.0], [0.0, 2600.0, 0.0, 1000.0], [1e-3, 1.0, 1e-5, 0.3], n_psi_check=0)
    assert keep.tolist() == [True, True, False, True]
    assert 0.03 < pull[0] < 0.1 and pull[1] > 0.1 and pull[2] < 0.01
    assert 0.01 < gw.max_single_pull(6000.0, 1.0) < 0.1
    assert gw.max_single_pull(6000.0, 1.0, lsf='gauss') < 1e-12


def test_selection_keeps_combined_change_below_tol():
    """Random 5-neighbour scenes: leaving out the dropped neighbours changes the shift by < tol at 40 random scan angles."""
    rng = np.random.default_rng(21)
    for _ in range(4):
        rho, pa = np.exp(rng.uniform(np.log(30), np.log(3000), 5)), rng.uniform(0, 2 * np.pi, 5)
        f = 10 ** (-0.4 * rng.uniform(0, 12, 5))
        dra, ddec = rho * np.sin(pa), rho * np.cos(pa)
        keep, _ = gw.select_neighbours(dra, ddec, f, n_psi_check=60)
        psi = rng.uniform(0, 2 * np.pi, 40)
        full, _ = gw.window_centroid(dict(dra=dra, ddec=ddec, flux_ratio=f), psi)
        kept, _ = gw.window_centroid(dict(dra=dra, ddec=ddec, flux_ratio=f * keep), psi)
        assert np.max(np.abs(full - kept)) < 0.01


# ---------------------------------------------------------------------------------------------------------------- step 3: AC direction, 2D windows
def test_window_spec_matches_verified_facts():
    """Rowell et al. 2021 Table 1; DR4 draft data model pp. 201, 207-208."""
    assert gw.window_spec(0) == dict(n_al=18, n_ac=12, ac_bin=1, two_d=True)
    assert gw.window_spec(1, 'AF1') == dict(n_al=18, n_ac=6, ac_bin=2, two_d=True)
    assert [gw.window_spec(g)['n_al'] for g in (2, 3)] == [18, 12]
    assert [gw.window_spec(g, 'AF1')['n_al'] for g in (2, 3)] == [12, 6]
    assert gw.window_spec(3)['n_ac'] * gw.window_spec(3)['ac_bin'] == 12
    with pytest.raises(ValueError):
        gw.window_spec(4)


def test_ac_profile_limits():
    for kind in gw.LSF_KINDS:
        assert gw.relative_ac_flux(0.0, kind) == 1.0
        assert gw.relative_ac_flux(500.0, kind) > 0.99                     # well inside the 12-pixel window
        assert 0.45 < gw.relative_ac_flux(gw.AC_WINDOW_HALF_MAS, kind) < 0.55   # on the window edge: about half of the light
    assert gw.relative_ac_flux(3000.0, 'gauss') < 1e-12
    assert 1e-3 < gw.relative_ac_flux(3000.0, 'diffraction') < 1e-2       # diffraction wings (ASSUMED shape)


def test_neighbour_outside_ac_window_gives_no_pull():
    """A bright neighbour 100 mas along scan but 5000 mas across scan: no pull with the Gaussian AC profile; with the diffraction AC
    wings a small pull, < 1 % of the pull of the same star inside the window."""
    psi = np.array([0.3])
    dra = 100.0 * np.sin(0.3) - 5000.0 * np.cos(0.3)
    ddec = 100.0 * np.cos(0.3) + 5000.0 * np.sin(0.3)
    far = dict(dra=[dra], ddec=[ddec], flux_ratio=[1.0])
    assert np.isclose(gw.along_scan_offsets(psi, [dra], [ddec])[0, 0], 100.0)
    assert np.isclose(gw.across_scan_offsets(psi, [dra], [ddec])[0, 0], 5000.0)
    shift_gauss, _ = gw.window_centroid(far, psi, lsf='gauss')
    shift_diffraction, _ = gw.window_centroid(far, psi, lsf='diffraction')
    inside, _ = gw.window_centroid_al(100.0, 1.0)
    assert abs(shift_gauss[0]) < 1e-12
    assert 0 < shift_diffraction[0] < 0.01 * inside[0]


def test_2d_window_collapses_to_1d():
    """Summed over AC, the 2D window is the 1D window times the AC fraction of each source; with all neighbours at AC offset 0 the
    2D fit gives exactly the 1D shift (the separable model factorizes)."""
    s, z, f = np.array([[120.0, -300.0]]), np.array([[400.0, -900.0]]), np.array([[0.3, 0.5]])
    _, _, two_d = gw.scene_window_2d(s, z, f, 18, 12, 1, 'diffraction', 7.0)
    _, one_d = gw.scene_window(s, f * gw.relative_ac_flux(z), 18, 'diffraction', np.array([7.0]))
    target_ac = gw.relative_ac_flux(0.0) * (gw.ac_profile(gw.ac_sample_centres(12), 0.0, gw.AC_PIXEL_MAS).sum())
    assert np.allclose(two_d.sum(-1), one_d * target_ac, rtol=1e-10)
    rng = np.random.default_rng(4)
    s, f = rng.uniform(-600, 600, (40, 2)), rng.uniform(0.05, 1, (40, 2))
    ph = rng.uniform(-29, 29, 40)
    a, _, _ = gw.window_centroid_2d(s, np.zeros_like(s), f, phase_mas=ph)
    b, _ = gw.window_centroid_al(s, f, 18, 'diffraction', ph)
    assert np.max(np.abs(a - b)) < 1e-6


def test_2d_symmetry_and_single_star():
    al, ac, flux = gw.window_centroid_2d(0.0, 0.0, 0.0, phase_mas=5.0)
    assert abs(al[0]) < 1e-12 and abs(ac[0]) < 1e-12 and abs(flux[0] - 1) < 1e-9
    al, ac, _ = gw.window_centroid_2d(0.0, 300.0, 0.3, phase_mas=0.0)      # neighbour straight across scan: no AL shift, AC shift toward it
    assert abs(al[0]) < 1e-9 and ac[0] > 1.0
    a1, c1, _ = gw.window_centroid_2d(80.0, 250.0, 0.4, phase_mas=0.0)
    a2, c2, _ = gw.window_centroid_2d(-80.0, -250.0, 0.4, phase_mas=0.0)
    assert abs(a1[0] + a2[0]) < 1e-6 and abs(c1[0] + c2[0]) < 1e-6


def test_transit_centroid_uses_window_classes():
    psi = np.linspace(0, np.pi, 7)
    scene = dict(dra=[150.0], ddec=[60.0], flux_ratio=[0.3])
    for g in (2, 3):
        out = gw.transit_centroid(scene, psi, g)
        spec, spec1 = gw.window_spec(g), gw.window_spec(g, 'AF1')
        assert np.allclose(out['af29_mas'], gw.window_centroid(scene, psi, spec['n_al'])[0])
        assert np.allclose(out['af1_mas'], gw.window_centroid(scene, psi, spec1['n_al'])[0])
        assert np.allclose(out['shift_mas'], (out['af1_mas'] + 8 * out['af29_mas']) / 9)
    out = gw.transit_centroid(scene, psi, 0)
    assert np.all(np.isfinite(out['shift_mas']))


# ---------------------------------------------------------------------------------------------------------------- step 4: colour
def _half_width_68(x, c):
    lo, hi = np.interp([0.15865, 0.84135], c, x)
    return 0.5 * (hi - lo)


def test_photon_weights_give_requested_colour():
    temps = []
    for nu in (1.25, 1.43, 1.6, 1.75):
        w, t = gw.photon_weights(nu)
        assert abs(np.sum(w * 1e3 / gw._LAMBDA_NM) - nu) < 1e-6 and abs(w.sum() - 1) < 1e-12
        temps.append(t)
    assert np.all(np.diff(temps) > 0)                                   # bluer = hotter
    with pytest.raises(ValueError):
        gw.photon_weights(3.0)


def test_redder_light_gives_wider_profiles():
    for kind in gw.LSF_KINDS:
        widths = [_half_width_68(*gw.lsf_cumulative(kind, nu)) for nu in (1.25, 1.43, 1.75)]
        assert widths[0] > widths[1] > widths[2]
        ac_widths = [_half_width_68(*gw.ac_cumulative(kind, nu)) for nu in (1.25, 1.75)]
        assert ac_widths[0] > ac_widths[1]
    assert abs(_half_width_68(*gw.lsf_cumulative('gauss', gw._NU_REF)) - 38.0) < 0.5   # Gaussian width scales as nu_ref / nu_eff


def test_colourless_lsf_is_unchanged():
    assert np.array_equal(gw.lsf_cumulative('diffraction')[1], gt.lsf_cumulative('diffraction')[1])
    assert np.array_equal(gw.lsf_cumulative(('diffraction', None))[1], gt.lsf_cumulative('diffraction')[1])


def test_same_colour_everywhere_is_a_single_lsf():
    s, f = np.array([[80.0, -250.0], [400.0, 30.0]]), np.array([0.3, 0.1])
    lsf = ('diffraction', 1.3)
    a, _ = gw.window_centroid_al(s, f, 18, lsf)
    b, _ = gw.window_centroid_al(s, f, 18, lsf, neighbour_lsf=[lsf, lsf])
    assert np.array_equal(a, b)
    scene = dict(dra=[150.0], ddec=[40.0], flux_ratio=[0.3], nu_eff=[1.3], target_nu_eff=1.3)
    psi = np.linspace(0, np.pi, 9)
    s1 = gw.along_scan_offsets(psi, [150.0], [40.0])
    ac1 = gw.across_scan_offsets(psi, [150.0], [40.0])
    ref, _ = gw.window_centroid_al(s1, 0.3 * gw.relative_ac_flux(ac1, lsf), 18, lsf)
    assert np.allclose(gw.window_centroid(scene, psi)[0], ref, atol=1e-12)


def test_redder_neighbour_pulls_more_in_the_wings():
    """Target nu_eff = 1.43, neighbour f = 0.3: a redder (wider) neighbour pulls less in the core (s = 100 mas) and more at s >= 250 mas;
    the differences are a few per cent."""
    target = ('diffraction', 1.43)
    pull = {nu: gw.window_centroid_al(np.array([100.0, 250.0, 400.0]), 0.3, 18, target, neighbour_lsf=[('diffraction', nu)])[0] for nu in (1.25, 1.43, 1.75)}
    assert pull[1.25][0] < pull[1.43][0] < pull[1.75][0]
    assert np.all(pull[1.25][1:] > pull[1.43][1:]) and np.all(pull[1.43][1:] > pull[1.75][1:])
    rel = np.abs(pull[1.25] / pull[1.43] - 1)
    assert np.all(rel > 0.01) and np.all(rel < 0.15)


def test_scene_colour_defaults():
    target, lsfs = gw.scene_lsfs(dict(flux_ratio=[0.2, 0.1], nu_eff=[1.3, 1.6]))
    assert target == ('diffraction', gw.NU_EFF_DEFAULT, 'linear') and lsfs == [('diffraction', 1.3, 'linear'), ('diffraction', 1.6, 'linear')]
    target, lsfs = gw.scene_lsfs(dict(flux_ratio=[0.2]))
    assert target == 'diffraction' and lsfs == ['diffraction']


def test_2d_with_colours_collapses_to_1d():
    s, f = np.array([[120.0, -300.0]]), np.array([[0.3, 0.5]])
    lsf, nb = ('diffraction', 1.43), [('diffraction', 1.25), ('diffraction', 1.7)]
    a, _, _ = gw.window_centroid_2d(s, np.zeros_like(s), f, phase_mas=np.array([3.0]), lsf=lsf, neighbour_lsf=nb)
    b, _ = gw.window_centroid_al(s, f, 18, lsf, np.array([3.0]), nb)
    assert np.isfinite(a).all() and abs(a[0] - b[0]) < 0.05 * abs(b[0])   # not exact: the AC profiles differ in colour


# ---------------------------------------------------------------------------------------------------------------- step 5a: settings for fitting
FIT = dict(lsf=('diffraction', None, 'cubic'), start='smooth')


def test_cubic_lsf_is_close_to_linear_and_smooth():
    u = np.linspace(-300, 300, 4001)
    lin = gw._cdf_and_density(u, 'diffraction')[0]
    cub, der = gw._cdf_and_density(u, FIT['lsf'])
    assert np.max(np.abs(lin - cub)) < 2e-5
    h = 1e-4
    numeric = (gw._cdf_and_density(u + h, FIT['lsf'])[0] - gw._cdf_and_density(u - h, FIT['lsf'])[0]) / (2 * h)
    assert np.allclose(der, numeric, atol=1e-7)                       # exact derivative of the cubic interpolant


def test_fitting_settings_give_a_smooth_pull():
    """With the linear LSF the pull jumps by 0.12 mas within 0.01 mas of s (spurious local minima); with the fitting settings it is smooth."""
    s = np.arange(40.0, 80.0, 0.01)
    p = gw.window_centroid_al(s, 1.0, **FIT)[0]
    assert np.abs(np.diff(p)).max() < 0.01
    assert np.abs(np.diff(gw.window_centroid_al(s, 1.0)[0])).max() > 0.1


def test_phase_spread():
    """Near-equal pair ~1.9 pixels apart: the one-star fit switches solution with the sub-pixel phase (spread of many mas); a faint
    neighbour gives a small spread; no neighbour gives none."""
    _, _, sd = gw.window_centroid_al(np.array([112.0, 112.0, 5000.0]), np.array([1.0, 0.05, 0.5]), phase_std=True, **FIT)   # 5000 mas: beyond the LSF grid
    assert sd[0] > 5.0 and sd[1] < 0.5 and sd[2] < 1e-9


def test_symmetric_phases():
    for n in (2, 4, 8):
        ph = gw.symmetric_phases(n)
        assert len(ph) == n and np.allclose(ph, -ph[::-1]) and np.all(np.abs(ph) < gw.GAIA_AL_PIXEL_MAS / 2)
    a = gw.window_centroid_al(np.array([150.0, -150.0]), 0.3, mean_phases=gw.symmetric_phases(4), **FIT)[0]
    assert abs(a[0] + a[1]) < 1e-6                                     # exactly antisymmetric with a symmetric phase set


def test_table_settings_are_still_the_default():
    a = gw.window_centroid_al(np.array([120.0]), 0.3)[0]
    b = gw.window_centroid_al(np.array([120.0]), 0.3, 18, 'diffraction', None, None, 'table', gw.TABLE_PHASES_MAS)[0]
    assert np.array_equal(a, b)


def test_2d_transit_spread_is_rms_over_ccds():
    """For '2d', transit_shift's spread is the rms over AF1 and the 8 AF2-9 windows, sqrt((s1^2 + 8 s29^2) / 9), so that dividing by
    sqrt(9) gives the spread of the transit mean for independent CCD phases."""
    s, ac, f = np.array([[120.0, -300.0]]), np.array([[250.0, 600.0]]), np.array([0.3, 0.15])
    lsf, ph = ('diffraction', None, 'cubic'), gw.symmetric_phases(4)
    _, spread = gw.transit_shift(s, ac, f, '2d', lsf, 'smooth', ph, phase_std=True, n_ac_phases=2, tol_mas=1e-6)
    var = {}
    for ccd in ('AF1', 'AF2-9'):
        spec = gw.window_spec(0, ccd)
        w = spec['ac_bin'] * gw.AC_PIXEL_MAS
        ms, vs = [], []
        for acp in (-w / 4, w / 4):
            m, _, _, sd = gw.window_centroid_2d(s, ac, f, spec['n_al'], spec['n_ac'], spec['ac_bin'], lsf, None, acp, None, 'smooth', ph, True, 1e-6)
            ms.append(m)
            vs.append(sd ** 2)
        var[ccd] = np.mean(vs, 0) + np.var(ms, 0)
    assert np.allclose(spread, np.sqrt((var['AF1'] + 8 * var['AF2-9']) / 9), rtol=1e-10)
