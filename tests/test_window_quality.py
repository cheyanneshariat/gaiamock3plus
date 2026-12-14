"""An unmodelled detector pattern must remain a poor image fit after convergence."""
import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus import gaiamock_tertiary as gt


def test_converged_fit_flags_image_structure_outside_the_model():
    cf = gm.read_in_C_functions()
    t = np.linspace(-2, 2, 24)
    psi = np.linspace(0.2, 6, len(t))
    pf = np.sin(2 * np.pi * t)
    u = 5 * pf + 3 * t * np.sin(psi) - 4 * t * np.cos(psi)
    x = u[:, None, None] + (np.arange(18) - 8.5) * gs.PIX
    model = 1e4 * gs.pixel_profile(x, u[:, None, None]) + 20
    unmodelled = 40 * (-1.0) ** np.arange(18)
    data = dict(t=t, psi=psi, plx_factor=pf, x=x, counts=model + unmodelled,
                sigma=np.ones_like(model), background=20.0, nu=None)
    start = dict(plx=5, pmra=3, pmdec=-4, log10_N=4, background=20)
    fit = gs.fit_samples(data, start, cf, orbit=False, neighbor=False, max_nfev=100)
    assert fit['success']
    assert fit['scientific_status'] == 'model_inadequate'
    assert 'excess_sample_residuals' in fit['flags']
    assert fit['uncertainty_status'] == 'requires_review'


def test_existing_centroid_fetch_delegates_to_exact_native_reader(monkeypatch):
    from gaiamock3plus import dr4_epoch_image as native
    called = []
    sentinel = object()

    def fetch(source_id, product):
        called.append((source_id, product))
        return sentinel

    monkeypatch.setattr(native, 'fetch_epoch_product', fetch)
    assert gt.fetch_epoch_astrometry_datalink(9007199254741003) is sentinel
    assert called == [(9007199254741003, 'EPOCH_ASTROMETRY')]
