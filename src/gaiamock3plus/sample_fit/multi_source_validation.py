"""Independent, bounded SIMULATION tests of a multi-source/unknown-host fitter.

The generator sums raw Gaia-reference profiles directly. It does not call the
new scene predictor. One fixed window assignment is used for every host trial.
This is a known-source-list experiment with an idealized 1D response.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus import gaiamock_samples as gs

ROOT = Path(__file__).resolve().parents[1]
SCAN_INPUT = ROOT / 'examples' / 'multi_source_scan_geometry.npz'
SETTINGS = dict(period_bounds=(30., 2000.), n_candidates=3, max_nfev=200)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def design():
    cases = [dict(identity=f'stars{n}_host{h}', n_stars=n, host=h, kind='matched')
             for n in (2, 3, 4) for h in range(n)]
    cases.extend([
        dict(identity='coincident_equal_sources', n_stars=2, host=1, kind='symmetric'),
        dict(identity='null_three_sources', n_stars=3, host=None, kind='null'),
        dict(identity='missing_catalog_star', n_stars=3, host=0, kind='missing'),
        dict(identity='wrong_lsf_shape', n_stars=3, host=1, kind='lsf_mismatch'),
        dict(identity='twelve_sample_host1', n_stars=3, host=1, kind='twelve'),
        dict(identity='brighter_offcenter_host', n_stars=2, host=1, kind='brighter')])
    cases.extend([dict(identity=f'imaging_epoch075_host{host}', n_stars=3,
                       host=host, kind='epoch', position_epoch_years=.75)
                  for host in range(3)])
    cases.append(dict(identity='imaging_epoch000_host0', n_stars=3, host=0,
                      kind='epoch', position_epoch_years=0.))
    return [dict(c, seed=1060000+i) for i, c in enumerate(cases)]


def generate(case, c_funcs):
    with np.load(SCAN_INPUT, allow_pickle=False) as old:
        take = np.unique(np.linspace(0, len(old['t'])-1, 32).round().astype(int))
        t, psi, pf = [old[name][take] for name in ['t', 'psi', 'plx_factor']]
    n = case['n_stars']
    relatives = np.array([[125., 75., 2., -1., -2., np.log10(.3)],
                          [-150., 130., -1.5, 2.5, 1., np.log10(.5)],
                          [100., -160., .5, -2., .4, np.log10(.25)]])[:n-1].copy()
    colors = np.array([1.48, 1.36, 1.60, 1.24])[:n].copy()
    if case['kind'] == 'symmetric':
        relatives[:] = 0.
        colors[:] = 1.48
    if case['kind'] == 'brighter':
        relatives[0, 5] = np.log10(2.)
    seed = case['seed']
    pointing = np.random.default_rng(np.random.SeedSequence([seed, 101]))
    external = np.random.default_rng(np.random.SeedSequence([seed, 102]))
    photon = np.random.default_rng(np.random.SeedSequence([seed, 103]))
    n_samples = 12 if case['kind'] == 'twelve' else 18
    base = np.array([0., 0., 5., 3., -4.])
    # The acquisition reference remains source0 for every possible orbital host.
    center = ((base[0]+base[3]*t)*np.sin(psi)
              +(base[1]+base[4]*t)*np.cos(psi)+base[2]*pf)
    centers = center[:, None]+pointing.normal(0., 20., (len(t), 2))
    x = centers[..., None]+(np.arange(n_samples)-(n_samples-1)/2)*gs.PIX
    fov = gs.fov_from_times(t)
    counts_scale = gs.counts_for_g(15., n_samples=n_samples)
    period = {'brighter': 620., 'twelve': 275.}.get(case['kind'], 400.)
    amplitude = 1.5
    if case['host'] is None:
        ox, oy = np.zeros_like(t), np.zeros_like(t)
    else:
        ox, oy = gt.keplerian_relative_orbit(t, period, 110., .3, .7, 1.1, 2.2,
                                            amplitude, c_funcs)
    relative_all = np.vstack([np.zeros(6), relatives])
    components = []
    along_scan = []
    for j, rel in enumerate(relative_all):
        ra = base[0]+rel[0]+(base[3]+rel[2])*t
        dec = base[1]+rel[1]+(base[4]+rel[3])*t
        if j == case['host']:
            ra, dec = ra+ox, dec+oy
        al = ra*np.sin(psi)+dec*np.cos(psi)+(base[2]+rel[4])*pf
        along_scan.append(al)
        profile = gs.gaia_profile(x, al[:, None, None], colors[j], fov[:, None, None])
        if case['kind'] == 'lsf_mismatch':
            displaced = gs.gaia_profile(x, al[:, None, None]+30., colors[j], fov[:, None, None])
            profile = .975*profile+.025*displaced
        components.append(counts_scale*10**rel[5]*profile)
    mean = np.sum(components, axis=0)+20.
    observed = photon.poisson(mean)+gs.READ_NOISE*photon.normal(size=mean.shape)
    sigma = np.sqrt(mean+gs.READ_NOISE**2)
    errors = np.array([3., 3., .3, .3, .4, .08])
    absolute_error = external.normal(size=(n, 6))*errors
    measured = relatives+absolute_error[1:]-absolute_error[0]
    if case['kind'] == 'symmetric':
        # This exact exchange-symmetry control has deliberately symmetric
        # external constraints, rather than noisy distinguishable identities.
        measured = relatives.copy()
    covariance = np.kron(np.eye(n-1)+np.ones((n-1, n-1)), np.diag(errors**2))
    fitted_n = n-1 if case['kind'] == 'missing' else n
    dimension = 6*(fitted_n-1)
    catalog = dict(source_ids=[f'star{j}' for j in range(fitted_n)],
        nu=colors[:fitted_n], mean=measured[:fitted_n-1],
        covariance=covariance[:dimension, :dimension],
        measurement_origin='independent simulated external relative astrometry and light ratios',
        common_reference='source0; full covariance includes shared reference errors')
    if case['kind'] == 'epoch':
        epoch = case['position_epoch_years']
        factors = np.array([.3, -.4])
        orbit_at_epoch = gt.keplerian_relative_orbit(np.array([epoch]), period,
            110., .3, .7, 1.1, 2.2, amplitude, c_funcs)
        displacement = np.array([orbit_at_epoch[0][0], orbit_at_epoch[1][0]])
        catalog['mean'][:, :2] += relatives[:, 2:4]*epoch+relatives[:, 4, None]*factors
        if case['host'] == 0:
            catalog['mean'][:, :2] -= displacement
        else:
            catalog['mean'][case['host']-1, :2] += displacement
        catalog.update(position_epoch_years=epoch, position_parallax_factors=factors,
            position_passband='G',
            measurement_origin='independent simulated G-photocenter positions at a known epoch, plus baseline relative motion/parallax and constant G light ratios')
    data = dict(t=t, psi=psi, plx_factor=pf, x=x, counts=observed, sigma=sigma,
        fov=fov, background=20., window='1d', n_samples=n_samples,
        n_neighbors=fitted_n-1, nu=colors[:fitted_n],
        lsf_model=gs.lsf_model('gaia_edr3', n_modes=0),
        response_scope='idealized 1D AL sum; no AC loss, window reassignment or gating')
    truth = dict(host=case['host'], source_ids=[f'star{j}' for j in range(n)],
        period_days=None if case['host'] is None else period,
        a0_mas=0. if case['host'] is None else amplitude, relative_parameters=relatives,
        nu=colors, base_astrometry=base, n_stars_generated=n, n_stars_fitted=fitted_n,
        n_samples=n_samples, n_transits=len(t), n_ccd=2, reference0_g_mag=15.,
        injected_orbit=dict(Tp_days=110., eccentricity=.3, omega=.7, inc=1.1, w=2.2),
        sky_orbit_x=ox, sky_orbit_y=oy,
        n_counts_reference_per_ccd=counts_scale,
        fixed_assumed_lsf=True, symmetric_external_constraints=case['kind']=='symmetric',
        twelve_sample_scope='12-sample geometry with WC1 reference response' if n_samples==12 else None)
    return data, catalog, truth, dict(mean=mean, components=np.array(components),
        positions_al=np.array(along_scan), external_relative_measurements=measured)


def fingerprints():
    names = ['sample_fit/multi_source.py', 'sample_fit/multi_source_validation.py',
             'gaiamock_samples.py', 'gaiamock.py', 'gaiamock_tertiary.py',
             'kepler_solve_astrometry.so']
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


def run(out, limit):
    from gaiamock3plus.sample_fit.multi_source import search_hosts
    out.mkdir(parents=True, exist_ok=True)
    config = jsonable(dict(cases=design(), settings=SETTINGS, sources=fingerprints(),
        scan_input=str(SCAN_INPUT), scan_sha256=hashlib.sha256(SCAN_INPUT.read_bytes()).hexdigest(),
        scope='SIMULATION; fixed instrument; known source list except missing-star challenge; all outcomes retained',
        no_SOAR_data=True))
    path = out/'design.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('changed configuration or source; use a new versioned output directory')
    path.write_text(json.dumps(config, indent=2)+'\n')
    ledger = out/'results.jsonl'
    rows = [json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else []
    done = {r['case']['identity'] for r in rows}
    cf = gm.read_in_C_functions()
    new = 0
    for case in design():
        if case['identity'] in done:
            continue
        if limit is not None and new >= limit:
            break
        started = time.monotonic()
        row = dict(case=case, experiment_type='SIMULATION')
        try:
            d, cat, truth, extra = generate(case, cf)
            result = search_hosts(d, cf, cat, seed=case['seed']+10000, **SETTINGS)
            inputs = {name: hashlib.sha256(np.asarray(d[name]).tobytes()).hexdigest()
                      for name in ['t', 'psi', 'plx_factor', 'x', 'counts', 'sigma']}
            row.update(status='completed', truth=truth, catalog=cat,
                       input_hashes=inputs, search=result)
            np.savez_compressed(out/(case['identity']+'_data.npz'),
                **{name: d[name] for name in ['t','psi','plx_factor','x','counts','sigma','fov']},
                true_mean=extra['mean'], true_components=extra['components'],
                true_al_positions=extra['positions_al'], true_sky_x=truth['sky_orbit_x'],
                true_sky_y=truth['sky_orbit_y'])
        except Exception as error:
            row.update(status='exception', error=repr(error), traceback=traceback.format_exc())
        row['elapsed_seconds'] = time.monotonic()-started
        with gzip.open(out/(case['identity']+'_result.json.gz'), 'wt') as stream:
            json.dump(jsonable(row), stream, allow_nan=False)
        compact = {k: v for k, v in row.items() if k != 'search'}
        search = row.get('search', {})
        compact['search_status'] = search.get('status')
        compact['chosen_host'] = search.get('chosen_host')
        with ledger.open('a') as stream:
            stream.write(json.dumps(jsonable(compact), allow_nan=False)+'\n')
        print(case['identity'], row['status'], search.get('status'), search.get('chosen_host'),
              round(row['elapsed_seconds'], 2), flush=True)
        new += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    run(args.out, args.limit)
