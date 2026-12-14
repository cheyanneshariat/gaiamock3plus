"""Independent simulated LSF calibration for the retained wrong-host challenge.

Raw truth is a 97.5/2.5 percent mixture of the published reference profile and
that profile displaced by 30 mas. The empirical fitted basis is different.
Training, held-out, and crowded-star photon streams are disjoint. All use one
cached scan schedule, fixed known generating noise, and idealized 1D windows.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import empirical_lsf as el
from gaiamock3plus.sample_fit import multi_source_validation as mv

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = dict(period_bounds=(30., 2000.), n_candidates=3,
                max_nfev=200, retry_max_nfev=200)


def isolated(nu, seed, label):
    with np.load(mv.SCAN_INPUT) as old:
        take = np.unique(np.linspace(0, len(old['t'])-1, 32).round().astype(int))
        t, psi, pf = [old[key][take] for key in ('t', 'psi', 'plx_factor')]
    rng = np.random.default_rng(seed)
    astro = rng.normal(size=5)*np.array([5., 5., 2., 3., 3.])
    astro[2] += 5.
    u = ((astro[0]+astro[3]*t)*np.sin(psi)
         +(astro[1]+astro[4]*t)*np.cos(psi)+astro[2]*pf)
    x = (u[:, None, None]+rng.normal(0., 30., (len(t), 2, 1))
         +(np.arange(18)-8.5)*gs.PIX)
    fov = gs.fov_from_times(t)
    raw = gs.gaia_profile(x, u[:, None, None], nu, fov[:, None, None])
    displaced = gs.gaia_profile(x, u[:, None, None]+30., nu, fov[:, None, None])
    profile = .975*raw+.025*displaced
    amplitude = gs.counts_for_g(14.5)*rng.uniform(.95, 1.05, (len(t), 2, 1))
    background = rng.uniform(12., 28., (len(t), 2, 1))
    mean = amplitude*profile+background
    counts = rng.poisson(mean)+gs.READ_NOISE*rng.normal(size=mean.shape)
    data = dict(t=t, psi=psi, plx_factor=pf, fov=fov, x=x, counts=counts,
                sigma=np.sqrt(mean+gs.READ_NOISE**2), window='1d', n_samples=18,
                background=20.)
    return dict(data=data, nu_eff=float(nu), label=label)


def save_json(path, value):
    path.write_text(json.dumps(mv.jsonable(value), indent=2, allow_nan=False)+'\n')


def calibrate(out):
    out.mkdir(parents=True, exist_ok=False)
    grid = np.asarray(gs.GAIA_NU)
    training = [isolated(nu, 1070000+10*j+k, f'lsf_train_{j}_{k}')
                for j, nu in enumerate(grid) for k in range(2)]
    heldout = [isolated(nu, 1071000+j, f'lsf_holdout_{j}')
               for j, nu in enumerate((1.30, 1.42, 1.54, 1.66))]
    configuration = dict(kind='SIMULATION', mixture_fraction=.025, offset_mas=30.,
        training_seeds=[1070000+10*j+k for j in range(len(grid)) for k in range(2)],
        heldout_seeds=list(range(1071000, 1071004)), n_transits=32, n_ccd=2,
        n_samples=18, calibrator_g_mag=14.5, max_nfev=80,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        empirical_source_sha256=hashlib.sha256(Path(el.__file__).read_bytes()).hexdigest(),
        scan_sha256=hashlib.sha256(mv.SCAN_INPUT.read_bytes()).hexdigest(),
        independent_streams=True, same_cached_scan_schedule=True,
        heldout_role='frozen-profile prediction with only each star astrometry/flux/background fitted',
        no_SOAR_data=True)
    save_json(out/'design.json', configuration)
    arrays = {}
    for star in training+heldout:
        for key, value in star['data'].items():
            if isinstance(value, np.ndarray):
                arrays[star['label']+'_'+key] = value
    np.savez_compressed(out/'isolated_inputs.npz', **arrays)
    started = time.monotonic()
    print('Fitting independent LSF:', len(training), 'training stars', flush=True)
    result = el.fit_calibration(training, nu_grid=grid, max_nfev=80,
        provenance=dict(kind='SIMULATION', training='independent isolated stars',
                        truth='raw shifted-profile mixture', no_target_samples=True))
    el.save_calibration(out/'calibration.npz', result)
    predicted = el.evaluate_isolated(heldout, result)
    reference = dict(result, model=gs.lsf_model('gaia_edr3', n_modes=0))
    baseline = el.evaluate_isolated(heldout, reference)
    report = dict(calibration=result['metadata'], heldout_calibrated=predicted,
        heldout_reference=baseline, elapsed_seconds=time.monotonic()-started,
        interpretation='independent synthetic calibration; no real instrument validation')
    save_json(out/'summary.json', report)
    print(json.dumps(mv.jsonable(report)), flush=True)


def target(out, calibration_path, name, probes):
    from gaiamock3plus.sample_fit.multi_source_calibration import search_calibration_ensemble
    out.mkdir(parents=True, exist_ok=False)
    calibration = el.load_calibration(calibration_path)
    case = next(c for c in mv.design() if c['identity'] == name)
    cf = gm.read_in_C_functions()
    data, catalog, truth, extra = mv.generate(case, cf)
    data['lsf_model'] = calibration['model']
    offsets = np.random.default_rng(1072000).normal(size=(probes, len(calibration['parameters'])))
    provenance = dict(identity_namespace='gaiamock_multi_host_followup_simulation',
        calibration_source_ids={s:s for s in calibration['metadata']['source_labels']},
        scene_source_ids={s:f'{name}:{s}' for s in catalog['source_ids']},
        independence_statement='Isolated-star photon/pointing seeds1070000+ are disjoint from target1060000+ streams. The cached scan schedule is shared.')
    save_json(out/'design.json', dict(case=case, settings=SETTINGS, probes=offsets,
        probe_seed=1072000, calibration_path=str(calibration_path.resolve()),
        calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        provenance=provenance,
        sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                 for name in ['sample_fit/multi_source.py', 'sample_fit/multi_source_calibration.py',
                              'sample_fit/multi_source_lsf_validation.py', 'sample_fit/multi_source_validation.py']},
        interpretation='finite sensitivity sample; no confidence coverage or host probabilities'))
    started = time.monotonic()
    result = search_calibration_ensemble(data, cf, catalog, calibration, offsets,
        provenance=provenance, search_kwargs=SETTINGS)
    with gzip.open(out/'result.json.gz', 'wt') as stream:
        json.dump(mv.jsonable(dict(result=result, case=case, truth=truth, catalog=catalog,
            elapsed_seconds=time.monotonic()-started)), stream, allow_nan=False)
    np.savez_compressed(out/'data.npz', **{k:data[k] for k in
        ['t','psi','plx_factor','x','counts','sigma','fov']}, true_mean=extra['mean'])
    print('Host sensitivity complete', name, 'seconds', time.monotonic()-started, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['calibrate', 'target'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--case', default='wrong_lsf_shape')
    parser.add_argument('--probes', type=int, default=3)
    args = parser.parse_args()
    if args.stage == 'calibrate':
        calibrate(args.out)
    else:
        target(args.out, args.calibration, args.case, args.probes)
