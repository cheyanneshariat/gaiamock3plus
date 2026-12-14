"""Round-trip tests for the measured 2D and 1D CCD responses."""
import numpy as np
import pytest
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit.dr4_psf import BrightWindowPSF, LineWindowLSF
from gaiamock3plus.sample_fit.dr4_line_response import DetectorLineLSF
from gaiamock3plus.sample_fit.dr4_window_errors import DR4WindowErrors
from gaiamock3plus.sample_fit.window_holdout import select_windows


class MeanCounts:
    """Return the requested Poisson mean. Keep finite centring offsets deterministic."""

    def poisson(self, value):
        return np.asarray(value).copy()

    def normal(self, size):
        return np.zeros(size)


@pytest.mark.parametrize("wc,mag", [("wc1", 14.4), ("wc2", 17.6)])
def test_colour_specific_profiles_and_intervals(wc, mag):
    response = DetectorLineLSF(wc, version=2)
    curves = response.curves(row=3, ccd=5, fov=1, year=2018., mu=983., nu=[1.32,1.52], g=mag)
    assert np.max(np.abs(curves[0] - curves[1])) > .001
    np.testing.assert_allclose(curves[:, ::16].sum(1), 1., atol=3e-6)
    errors = DR4WindowErrors(wc)
    width = errors.half_width([1., 2.], mag, 1.45)
    np.testing.assert_allclose(width[1], 2*width[0])
    assert width[0] > 1.
    core, wing = errors.half_width(1., mag, 1.45, offset_al_mas=[0.,200.])
    assert core > wing
    assert errors.half_width(1., mag, 1.45, coverage=.95) > width[0]
    with pytest.raises(ValueError, match="support"):
        errors.half_width(1., mag, .5)
    with pytest.raises(ValueError, match="ungated"):
        errors.half_width(1., mag, 1.45, gate=4)
    args = dict(primary_g=mag, primary_nu=1.45, companion_nu=1.45, source_electrons=40000.,
                background_e=20.,row=3,ccd=5,fov=1,year=2018.,mu=983.,phases=[-.25,.25])
    same = response.unmasked_centroid_pull([0.,100.],flux_ratio=.2,**args)
    # At the same sky position equal colours can still have a small within-gate magnitude term.
    assert np.max(abs(same[0])) < 1.0 and np.all((same[1]>0)&(same[1]<100.))
    red = response.unmasked_centroid_pull([0.,100.],flux_ratio=.2,**dict(args,companion_nu=1.32))
    assert not np.allclose(red,same,atol=.001)
    assert np.all(response.unmasked_centroid_pull([0.,100.],flux_ratio=0.,**args)==0.)


def test_bright_uncertainty_uses_the_region_and_exposure_gate():
    errors = DR4WindowErrors("wc0")
    kw = dict(g_mag=9., nu_eff=1.45, gate=7, source_electrons=5e5)
    limits = errors.half_width(1., relative_peak=[.5,.03,.001], **kw)
    assert limits[0] > limits[1] > limits[2] > 1.
    with pytest.raises(ValueError, match="gate"):
        errors.half_width(1., 9., 1.45, relative_peak=.5, source_electrons=5e5, gate=6)


@pytest.mark.parametrize("wc", ["wc1", "wc2"])
def test_detector_lines_mock_and_fit(wc):
    response = DetectorLineLSF(wc)
    data, parameters = system(response, (1.44, 1.47))
    native = gs.model_counts(parameters, data, gm.read_in_C_functions())
    np.testing.assert_allclose(native, data["counts"], rtol=2e-8, atol=2e-5)
    keep = np.arange(len(data["t"])) % 2 == 0
    subset = select_windows(data, keep)
    np.testing.assert_allclose(gs.model_counts(parameters, subset, gm.read_in_C_functions()),
                               native[keep], rtol=2e-8, atol=2e-5)
    assert not np.array_equal(data["dr4_line_curves"][0, 0], data["dr4_line_curves"][0, 1])
    p = np.arange(-15, 16)[None, :] * 58.933
    for shift in (0., 11.3, -18.9):
        h = response.evaluate(p-shift, row=3, ccd=5, fov=1, year=2017.5, mu=983., nu=1.44, g=14.5 if wc=="wc1" else 18.)
        np.testing.assert_allclose(h.sum(), 1., atol=1e-6)


def system(response, colours, with_neighbour=True):
    t = np.linspace(-2, 2, 24)
    psi = np.arange(len(t)) * 0.81
    pf = np.cos(t * 6.3)
    pac = np.sin(t * 6.3)
    mag = 10.0 if response.window == "2d" else (14.5 if response.n_samples == 18 else 18.5)
    gate = np.where(np.arange(len(t)) % 2, 7, 8) if response.window == "2d" else 0
    detector = dict(row=3, ccd=[2, 5], gate=gate, fov=1 + np.arange(len(t)) % 2, mu=900)
    nb = dict(dra=128.0, ddec=-83.0, pmra_rel=0.0, pmdec_rel=0.0, flux_ratio=0.32) if with_neighbour else None
    d = gs.simulate_windows(
        t,
        psi,
        pf,
        (0.0, 0.0, 3.0, 1.0, -1.0),
        (t * 0, t * 0),
        nb,
        mag,
        MeanCounts(),
        colours=colours,
        window=response.window,
        pf_ac=pac,
        dr4_response=response,
        detector=detector,
    )
    p = np.zeros(len(gs.NAMES))
    p[:5] = [0, 0, 3, 1, -1]
    p[5] = 400
    if nb:
        p[[12, 13, 16]] = [128, -83, np.log10(0.32)]
    else:
        p[16] = -np.inf
    p[17:19] = [np.log10(d["n_counts"]), float(d["background"])]
    return d, p


@pytest.mark.parametrize(
    "kind,colours", [("wc0", (1.45, 1.55)), ("wc1", (1.39, 1.48)), ("wc2", (1.18, 1.20))]
)
def test_mock_window_model_round_trip(kind, colours):
    response = BrightWindowPSF() if kind == "wc0" else LineWindowLSF(kind)
    d, p = system(response, colours)
    core = gm.read_in_C_functions()
    np.testing.assert_allclose(gs.model_counts(p, d, core), d["counts"], rtol=2e-8, atol=2e-5)
    rows = np.arange(len(d["t"])) % 3 == 0
    sliced = select_windows(d, rows)
    np.testing.assert_allclose(gs.model_counts(p, sliced, core), d["counts"][rows], rtol=2e-8, atol=2e-5)
    if kind == "wc0":
        start = dict(zip(gs.NAMES, p))
        start.update(dra=124.0, ddec=-80.0, log10_f=np.log10(0.30))
        fit = gs.fit_samples(d, start, core, orbit=False, max_nfev=120)
        assert fit["chi2"] / d["counts"].size < 1e-8
        np.testing.assert_allclose(fit["flux_ratio"], 0.32, rtol=2e-5)
        u = gs._positions(d["t"], d["psi"], d["plx_factor"], p[:5], d["t"] * 0, d["t"] * 0, None)[0]
        for free_flux in (True, False):
            measured = gs.deblended_centroids(d, p, window_photometry=free_flux, c_funcs=core)[3]
            np.testing.assert_allclose(measured, u, atol=3e-4)


def test_phase_conservation_and_finite_aperture():
    psf = BrightWindowPSF()
    ctx = dict(row=3, ccd=5, fov=1, gate=7, mu=900, year=2017.5, nu=1.45, g_mag=10.0)
    z, x = np.mgrid[-10:11, -15:16]
    for px, pz in [(0.23, 0.4), (-0.12, -0.05), (0.71, 0.83), (0.0, 0.0)]:
        full = psf.evaluate(((x - px) * 58.933)[None], ((z - pz) * 176.8)[None], **ctx)[0]
        assert np.min(full) >= 0
        np.testing.assert_allclose(full.sum(), 1.0, atol=2e-6)
        assert full[4:16, 6:24].sum() < 1.0
    d, p = system(psf, (1.45, 1.45), False)
    _, _, _, obs, _ = gs.window_centroids(d)
    pos = gs._positions(d["t"], d["psi"], d["plx_factor"], p[:5], d["t"] * 0, d["t"] * 0, None)[0]
    np.testing.assert_allclose(obs, pos, atol=3e-4)
    with pytest.raises(ValueError, match="No training"):
        psf.evaluate(x[None], z[None], **dict(ctx, row=4, ccd=9))
