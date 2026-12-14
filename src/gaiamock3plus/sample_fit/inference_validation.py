"""Fresh, resource-bounded tests of assessed period ranges.

All cases retain two of eight simulated CCD windows per FoV transit. This
reduces cost and describes a conditional validation design, not DR4 completeness.
Target noise, scans, independent imaging measurements and Gaussian calibration
measurements use new streams. No injected period enters the orbit search.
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
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import coverage_validation as cv
from gaiamock3plus.sample_fit import empirical_lsf as el
from gaiamock3plus.sample_fit import independent_recovery as ir
from gaiamock3plus.sample_fit import readiness_validation as rv
from gaiamock3plus.sample_fit import window_inference as wi

SEARCH = dict(n_candidates=3, n_rounds=2, period_range=(10., 1e4),
              max_nfev=600, fit_dplx=True, window_photometry=True)
PROFILE = dict(period_bounds=(10., 1e5), n_grid=9, local_points=5,
               max_nfev=100, crossing_refinements=2)
GROUPS = [('nominal', 4, {}), ('weak', 8, {'a0': .2}),
          ('partial', 8, {'period': 4000.}), ('null', 4, {'a0': 0.})]


def design():
    cases = []
    for group_index, (name, n, overrides) in enumerate(GROUPS):
        for i in range(n):
            case = dict(scene='synthetic_linear_light_contamination', scenario=name,
                g_mag=15., a0=1.5, period=400., ecc=.3, rho=100., f=.3,
                geometry=i % 4, sky_position=cv.SKY[i % 4],
                seed=1013000+group_index*100+i, independent_streams=True,
                realization_id=f'fresh_{name}_{i:02d}')
            case.update(overrides)
            cases.append(case)
    return cases


def make_scene(case, center, cf):
    data, truth, aux = cv.generate(case, center, cf)
    indices = [0, 7]
    for name in ('x', 'counts', 'sigma'):
        data[name] = data[name][:, indices].copy()
    truth.update(n_ccd_per_transit=2, n_sample_values=int(data['counts'].size),
                 retained_ccd_indices=indices, validation_data_scope='two of eight CCDs per transit')
    measured = cv.draw_calibration(center, case['seed'])
    data['lsf_model'] = measured['model']
    return data, truth, aux, measured


def compact(value):
    excluded = {'model_counts', 'window_photometry_covariance', 'window_photometry_conditional_covariance'}
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if k not in excluded}
    if isinstance(value, (tuple, list)):
        return [compact(v) for v in value]
    return ir.jsonable(value)


def save(path, value):
    with gzip.open(path, 'wt') as handle:
        json.dump(compact(value), handle, allow_nan=False)


def restore_fit(fit):
    if fit is None:
        return None
    for key in ('p', 'errors', 'covariance', 'free_indices'):
        if key in fit:
            fit[key] = np.asarray(fit[key], dtype=int if key == 'free_indices' else float)
    return fit


def read_state(path):
    with gzip.open(path, 'rt') as handle:
        state = json.load(handle)
    state['fit'] = restore_fit(state['fit'])
    info = state['search_info']
    if info.get('no_orbit'):
        info['no_orbit'] = restore_fit(info['no_orbit'])
    info['candidates'] = [(np.nan if p is None else p, restore_fit(f)) for p, f in info.get('candidates', [])]
    return state


def _config(path, value):
    value = compact(value)
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError('design or numerical sources changed; use a new versioned directory')
    path.write_text(json.dumps(value, indent=2)+'\n')


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def search(out, calibration, limit):
    center = el.load_calibration(calibration)
    _config(out/'search_design.json', dict(cases=design(), settings=SEARCH,
        calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),
        sources=rv.source_fingerprint(), this_source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='synthetic counts and independent Gaussian calibration measurements; CCD0/7 retained'))
    ledger = out/'search_results.jsonl'
    done = {r['case']['realization_id'] for r in _rows(ledger)}
    cf = gm.read_in_C_functions()
    attempted = 0
    for case in design():
        if case['realization_id'] in done:
            continue
        if limit is not None and attempted >= limit:
            break
        start = time.monotonic()
        row = dict(case=case, simulation_only=True)
        try:
            data, truth, aux, measured = make_scene(case, center, cf)
            fit, info = gs.search_samples(data, cf, prior=aux['prior'], **SEARCH)
            success = bool(fit is not None and fit.get('success') and info.get('no_orbit', {}).get('success'))
            row.update(success=success, truth=truth, scan_sha256=aux['scan_sha256'],
                counts_sha256=hashlib.sha256(data['counts'].tobytes()).hexdigest(),
                calibration_parameters=measured['parameters'].tolist(),
                delta_bic=info.get('delta_bic'), prior=aux['prior'],
                native_P=None if fit is None else fit['p'][5],
                native_sigma_P=None if fit is None else fit['errors'][5],
                correct_point_period=success and truth['a0'] > 0 and abs(fit['p'][5]/truth['P']-1) < .05)
            save(out/(case['realization_id']+'_state.json.gz'), dict(fit=fit, search_info=info))
        except Exception as error:
            row.update(success=False, status='exception', error=repr(error), traceback=traceback.format_exc())
        row['elapsed_seconds'] = time.monotonic()-start
        with ledger.open('a') as handle:
            handle.write(json.dumps(compact(row), allow_nan=False)+'\n')
        print(case['realization_id'], row['success'], row.get('native_P'), round(row['elapsed_seconds'], 2), flush=True)
        attempted += 1


def contains(report, truth_period, level):
    ranges = report.get('supported_ranges', {}).get(str(float(level)), [])
    return any(r['lower_days'] <= truth_period <= r['upper_days'] for r in ranges)


def infer(out, calibration, limit):
    center = el.load_calibration(calibration)
    sources = ['sample_fit/period_inference.py', 'sample_fit/calibrated_profile.py',
               'sample_fit/window_inference.py', 'sample_fit/empirical_lsf.py', __file__]
    _config(out/'inference_design.json', dict(settings=PROFILE,
        calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),
        sources={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in sources},
        pre_screen='native image/model gates and native delta BIC >10; no injected truth gate',
        interval_scope='finite-search profiled Gaussian calibration; objective thresholds are uncalibrated LR approximations'))
    ledger = out/'inference_results.jsonl'
    done = {r['case']['realization_id'] for r in _rows(ledger)}
    cf = gm.read_in_C_functions()
    attempted = 0
    for source in _rows(out/'search_results.jsonl'):
        case = source['case']
        identity = case['realization_id']
        if identity in done:
            continue
        if limit is not None and attempted >= limit:
            break
        start = time.monotonic()
        row = dict(case=case, truth=source.get('truth'), search_success=source['success'],
                   native_P=source.get('native_P'), native_sigma_P=source.get('native_sigma_P'),
                   correct_point_period=source.get('correct_point_period'), delta_bic=source.get('delta_bic'))
        try:
            state = read_state(out/(identity+'_state.json.gz'))
            data, truth, aux, measured = make_scene(case, center, cf)
            assert compact(truth) == source['truth']
            assert hashlib.sha256(data['counts'].tobytes()).hexdigest() == source['counts_sha256']
            np.testing.assert_array_equal(measured['parameters'], source['calibration_parameters'])
            result = wi.assess_window_fit(state['fit'], state['search_info'], data, cf, measured,
                                         period_options=PROFILE)
            save(out/(identity+'_period.json.gz'), result)
            report = result.get('reporting', {})
            row.update(status=result['status'], reporting=report,
                best_refit_P=result.get('best_refit_period_days'),
                assessed_range_available=bool(report.get('supported_ranges')),
                profiled=result.get('approximation') is not None,
                successful_nodes=sum(n.get('success', False) for n in result.get('nodes', [])),
                attempted_nodes=len(result.get('nodes', [])),
                failed_mode_refits=sum(not a.get('success') for a in result.get('mode_attempts', [])))
            # Truth is used only to evaluate the retained output after inference.
            if truth['a0'] > 0 and report.get('supported_ranges'):
                row['contains_truth_delta1'] = contains(report, truth['P'], 1.)
                row['contains_truth_delta3p84'] = contains(report, truth['P'], 3.84)
        except Exception as error:
            row.update(status='exception', error=repr(error), traceback=traceback.format_exc())
        row['elapsed_seconds'] = time.monotonic()-start
        with ledger.open('a') as handle:
            handle.write(json.dumps(compact(row), allow_nan=False)+'\n')
        print(identity, row['status'], row.get('contains_truth_delta3p84'), round(row['elapsed_seconds'], 2), flush=True)
        attempted += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('search', 'infer'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--calibration', default='examples/isolated_star_calibration_simulation_v1.npz')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (search if args.phase == 'search' else infer)(args.out, args.calibration, args.limit)
