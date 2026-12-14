import numpy as np
import pytest
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit.multi_source import scene_prediction
from gaiamock3plus.sample_fit.multi_source_plots import native_host_parameters


@pytest.mark.parametrize('host', [0, 1, 2])
def test_export_host_astrometry_matches_native_al_prediction(host):
    cf = gm.read_in_C_functions()
    t = np.linspace(-1., 2., 10)
    data = dict(t=t, psi=np.linspace(0., 5., 10), plx_factor=np.sin(t),
        x=np.broadcast_to(np.arange(18)[None, None, :]*gs.PIX, (10, 1, 18)).copy(),
        counts=np.ones((10, 1, 18)), sigma=np.ones((10, 1, 18)),
        window='1d', lsf_model=gs.lsf_model('gaia_edr3'), fov=np.ones(10, int))
    cat = dict(source_ids=['a', 'b', 'c'], nu=[1.48, 1.36, 1.60],
        mean=np.zeros((2, 6)), covariance=np.eye(12))
    p = np.r_[[2., -3., 5., 3., -4., 370., .7, .3, 1., .5, -.3, .8],
              [125., 75., 2., -1., -2., -.5], [-150., 130., -1.5, 2.5, 1., -.3]]
    old = p.copy()
    export = native_host_parameters(dict(p=p, host_index=host, source_ids=cat['source_ids']))
    scene = scene_prediction(p, data, cf, cat, host)
    from gaiamock3plus import gaiamock_tertiary as gt
    X, Y = gt._orbit_basis(t, *export[5:8], cf)
    al, _ = gs._positions(t, data['psi'], data['plx_factor'], export[:5],
        export[9]*X+export[11]*Y, export[8]*X+export[10]*Y, None)
    np.testing.assert_allclose(al, scene['positions'][host], atol=1e-12)
    np.testing.assert_array_equal(p, old)


def test_null_has_no_host_parameter_export():
    with pytest.raises(ValueError):
        native_host_parameters(dict(host_index=None, source_ids=['a', 'b'], p=np.zeros(18)))
