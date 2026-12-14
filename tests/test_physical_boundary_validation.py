"""Independent scene superposition and explicit capability boundaries."""
import numpy as np
import pytest
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import physical_boundary_validation as pb
from gaiamock3plus.sample_fit import keplerian_window as kw


def tiny_data(two_d=False):
    x = np.broadcast_to((np.arange(18)-8.5)*gs.PIX, (3,2,18)).copy()
    shape=(3,2,gs.N_AC,18) if two_d else x.shape
    d=dict(x=x,counts=np.zeros(shape),sigma=np.ones(shape),t=np.array([0.,.2,.9]),
           fov=np.array([1,2,1]),n_counts=25000.,background=7.)
    if two_d:
        d.update(window='2d',z=np.broadcast_to((np.arange(gs.N_AC)-(gs.N_AC-1)/2)*gs.AC_PIX,(3,2,gs.N_AC)))
    return d


@pytest.mark.parametrize('two_d',[False,True])
def test_coincident_sources_and_arbitrary_split_conserve_pixels(two_d):
    d=tiny_data(two_d)
    position=(np.array([2.,-9.,15.]),np.array([12.,7.,-4.]))
    single=pb.sum_scene_profiles(d,[position],[1.0],[1.48])
    split=pb.sum_scene_profiles(d,[position,position],[.27,.73],[1.48,1.48])
    assert np.allclose(split,single,rtol=2e-15,atol=2e-12)
    assert np.all(single >= d['background'])


def test_variable_neighbor_changes_relative_shape_after_total_flux_is_removed():
    d=tiny_data()
    a=(np.zeros(3),np.zeros(3))
    b=(np.full(3,130.),np.zeros(3))
    variable=pb.sum_scene_profiles(d,[a,b],[1.,np.array([.1,.3,.6])],[1.48,1.36])-d['background']
    constant=pb.sum_scene_profiles(d,[a,b],[1.,.3],[1.48,1.36])-d['background']
    v=variable/variable.sum(-1,keepdims=True)
    c=constant/constant.sum(-1,keepdims=True)
    assert np.allclose(v[1],c[1])
    assert np.max(np.abs(v[0]-c[0])) > 0.01
    assert np.max(np.abs(v[2]-c[2])) > 0.01


def test_two_luminous_components_kepler_mass_and_light_centroid_identity():
    beta,q=.2,.6/1.3
    a_rel=(1.3*(400./365.25)**2)**(1/3)*5.
    a0=abs(beta-q)*a_rel
    relative=np.array([-1.,0.,.75])*a_rel
    primary,secondary=-q*relative,(1-q)*relative
    assert np.allclose((1-beta)*primary+beta*secondary,(beta-q)*relative)
    assert np.allclose((1-q)*primary+q*secondary,0)
    assert np.isclose((a_rel/5)**3/(400./365.25)**2,1.3)
    assert 1.0 < a0 < 2.0
    assert np.isclose((1-beta)*1.4+beta*1.8,1.48)


def test_capabilities_never_promote_misspecified_diagnostic_to_production():
    assert pb.scene_capability('brighter_neighbor')['production_supported']
    for name in ('two_neighbors','three_neighbors','variable_neighbor','finite_same_color',
                 'finite_different_colors','bright_2d_geometry','faint_wc2_geometry'):
        item=pb.scene_capability(name)
        assert not item['production_supported']
        assert len(item['limitation']) > 20


def test_public_exact_fit_still_rejects_missing_mass_measurement():
    # This API gate is distinct from the new independent image-only diagnostic.
    d=tiny_data()
    d.update(psi=np.array([0.,1.,2.]),plx_factor=np.array([0.,.5,-.2]))
    with pytest.raises(ValueError,match='total_mass_prior'):
        kw.fit_keplerian_windows(d,{},None,{},total_mass_prior=None,mass_fraction_prior=(.3,.05))
