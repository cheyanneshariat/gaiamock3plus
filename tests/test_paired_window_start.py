"""Use the RV timing once to initialize a shared bound orbit with CCD windows."""

import numpy as np
import pytest

from gaiamock3plus import fit_orbits
from gaiamock3plus.orbit_examples import bound_sb2_example


@pytest.fixture(scope="module")
def example():
    windows, pairs, truth = bound_sb2_example(seed=1817, n_samples=12)
    inner = dict(ra=0., dec=0., pmra=0., pmdec=0., plx=18.3, P=11.,
                 phi_p=0., ecc=0., A=0., B=0., F=0., G=0., log10_f=np.log10(.13))
    options = dict(inner_start=inner, outer_start=dict(inc=.9, omega=.4), period_start="paired_rv",
                   free_inner=("ra","dec","pmra","pmdec","plx","log10_f"),
                   total_mass_prior=(.55,.09), mass_fraction_prior=(.23,.06))
    return windows, pairs, truth, options


def fit(windows, pairs, options, **kwargs):
    return fit_orbits(windows=windows, paired_rv=pairs, window_model="paired_rv", n_orbits=2,
                      period_bounds=(180.,1600.), window_options=options, **kwargs)


def test_blind_rv_start_matches_explicit_single_likelihood(example):
    windows, pairs, truth, options = example
    auto = fit(windows, pairs, options)
    seed = auto["details"]["rv_derived_outer_start"]
    assert set(options["outer_start"]) == {"inc", "omega"}
    assert seed["period"] == auto["details"]["rv_period_search"]["best"]["orbit"].period_days
    assert abs(auto["fit"]["outer"]["period"] / truth["outer_period_days"] - 1.) < .015
    supplied = fit(windows, pairs, dict(options, outer_start=seed, period_start="supplied"))
    assert auto["fit"]["n_pairs"] == len(pairs["t_day"])
    assert auto["fit"]["n_window_samples"] == windows["counts"].size
    for key in ("chi2_window", "chi2_rv", "chi2_prior", "objective"):
        assert auto["fit"][key] == pytest.approx(supplied["fit"][key], rel=1e-9, abs=1e-9)


def test_no_localized_rv_start_retains_search(example):
    windows, pairs, truth, options = example
    velocity = pairs["rv_kms"]
    mean = velocity.mean(axis=1)
    null = dict(pairs, rv_kms=velocity - mean[:, None] + 7.)
    result = fit(windows, null, options, paired_mass_fraction=.5)
    assert result["fit"] is None
    assert result["status"] == "no_localized_rv_start"
    assert not result["details"]["joint_fit_attempted"]
    assert result["details"]["rv_period_search"]["period_assessment"][0]["reported_period_days"] is None


def test_refuse_to_fix_rv_derived_period_or_mix_clocks(example):
    windows, pairs, _, options = example
    with pytest.raises(ValueError, match="allow period"):
        fit(windows, pairs, dict(options, free_outer=["mass_fraction"]))
    with pytest.raises(ValueError, match="time reference"):
        fit(windows, dict(pairs, reference_epoch_jd=pairs["reference_epoch_jd"]+1), options)


@pytest.mark.parametrize("parameter", ["a_rel_mas", "mass_fraction"])
def test_uncertain_external_measurements_cannot_become_implicit_fixed_values(example, parameter):
    windows, pairs, _, options = example
    outer_keys = {"period", "phi_p", "ecc", "omega", "inc", "w", "a_rel_mas", "mass_fraction"}
    with pytest.raises(ValueError, match="independent fixed values"):
        fit(windows, pairs, dict(options, free_outer=sorted(outer_keys - {parameter})))
