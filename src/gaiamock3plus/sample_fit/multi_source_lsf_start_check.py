"""Cross-LSF local-start diagnostic on one saved simulated crowded scene.

For each saved calibration member, restart each host from that host's old
fixed-reference-LSF fit. These are data-derived starts. No injected orbital
parameter initializes a fit. This bounded test can reveal missed minima but
cannot certify global search completeness or an accurate instrument model.
Resource limits are imposed by the caller's process wrapper.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import shutil
import time

import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import empirical_lsf as el
from gaiamock3plus.sample_fit import multi_source as ms
from gaiamock3plus.sample_fit import multi_source_ccd_validation as ccd
from gaiamock3plus.sample_fit import multi_source_validation as mv
from gaiamock3plus.sample_fit.calibrated_profile import calibration_factor

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent/'work'
ENSEMBLE = WORK/'window_multi_host_followup_20261103/lsf_target_v1'
ORIGINAL = WORK/'window_multi_host_20261103/campaign_v2'
SETTINGS = dict(period_bounds=(30., 2000.), max_nfev=200, retry_max_nfev=200)


def fingerprints():
    answer = ccd.fingerprints()
    for name in ('sample_fit/multi_source_lsf_start_check.py',
                 'sample_fit/empirical_lsf.py', 'sample_fit/calibrated_profile.py'):
        answer[name] = ccd._sha(ROOT/name)
    return answer


def table(calibration, parameters):
    grid = np.asarray(calibration['nu_grid'])
    n_shape = 2*len(grid)*len(el.CENTERS_MAS)
    p = np.asarray(parameters, float)
    if p.shape != (n_shape+2,) or not np.all(np.isfinite(p)):
        raise ValueError('saved calibration parameters are malformed')
    model = el._table_from_parameters(grid,
        p[:n_shape].reshape(2, len(grid), len(el.CENTERS_MAS)), p[n_shape:])
    model['calibration_id'] = calibration['metadata']['data_sha256']
    return model


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    with gzip.open(ENSEMBLE/'result.json.gz', 'rt') as stream:
        saved = json.load(stream)
    with gzip.open(ORIGINAL/'wrong_lsf_shape_result.json.gz', 'rt') as stream:
        old = json.load(stream)
    design = json.loads((ENSEMBLE/'design.json').read_text())
    calibration_path = Path(design['calibration_path'])
    if ccd._sha(calibration_path) != design['calibration_sha256']:
        raise ValueError('saved independent calibration file changed')
    calibration = el.load_calibration(calibration_path)
    case = next(c for c in mv.design() if c['identity'] == 'wrong_lsf_shape')
    if saved['case'] != case or old['case'] != case:
        raise ValueError('saved scene identity differs')
    cf = gm.read_in_C_functions()
    data, catalog, truth, extra = mv.generate(case, cf)
    available = dict(data, true_mean=extra['mean'], true_components=extra['components'],
        true_al_positions=extra['positions_al'], true_sky_x=truth['sky_orbit_x'],
        true_sky_y=truth['sky_orbit_y'])
    verification = []
    inputs = [ENSEMBLE/'data.npz', ORIGINAL/'wrong_lsf_shape_data.npz']
    for path in inputs:
        with np.load(path, allow_pickle=False) as raw:
            for key in raw.files:
                np.testing.assert_array_equal(available[key], raw[key])
            verification.append(dict(path=str(path), exact_arrays=list(raw.files)))
    for record in (saved, old):
        if ccd._json_hash(catalog) != ccd._json_hash(record['catalog']):
            raise ValueError('independent catalog changed')
        if ccd._json_hash(truth) != ccd._json_hash(record['truth']):
            raise ValueError('injected scene changed')
    for key, digest in old['input_hashes'].items():
        if ccd._array_hash(data[key]) != digest:
            raise ValueError('original input hash mismatch: '+key)
    starts = {host['host']: host['fit'] for host in old['search']['hosts']}
    if set(starts) != set(catalog['source_ids']):
        raise ValueError('original successful fits must cover each source')
    for label, fit in starts.items():
        p = np.asarray(fit['p'])
        if (not fit['success'] or p.shape != (12+6*(len(starts)-1),)
                or not np.all(np.isfinite(p))):
            raise ValueError('unusable original host start: '+label)
    members = saved['result']['members']
    if len(members) != 4 or [m['index'] for m in members] != list(range(4)):
        raise ValueError('expected exactly the four saved calibration members')
    factor = calibration_factor(calibration)
    tables = []
    for member in members:
        expected = calibration['parameters']+factor@np.asarray(member['whitened_offset'])
        np.testing.assert_array_equal(expected, member['calibration_parameters'])
        model = table(calibration, member['calibration_parameters'])
        configured = dict(data, lsf_model=model)
        # Confirm the reconstructed profile reproduces the saved objective at
        # every saved blind-search solution. This is evaluation, not refitting.
        objectives = []
        for host in member['result']['hosts']:
            fit = host['fit']
            if fit is None or not fit['success']:
                raise ValueError('saved ensemble host fit is unavailable')
            r = ms.scene_residual(np.asarray(fit['p']), configured, cf, catalog, host['host'])
            objective = float(r@r)
            np.testing.assert_allclose(objective, fit['objective'], rtol=1e-12, atol=1e-8)
            objectives.append(dict(host=host['host'], recomputed_objective=objective,
                                   saved_objective=fit['objective']))
        tables.append(model)
        verification.append(dict(member=member['index'], objective_checks=objectives,
            profile_sha256=ccd._array_hash(model['nominal_fov'])))
    sources = [ENSEMBLE/'result.json.gz', ENSEMBLE/'design.json',
               ORIGINAL/'wrong_lsf_shape_result.json.gz', calibration_path]+inputs
    original_hashes = {str(path): ccd._sha(path) for path in sources}
    preserved = out/'paired_originals'
    preserved.mkdir()
    for index, path in enumerate(sources):
        shutil.copyfile(path, preserved/f'{index}_{path.name}')
    row = dict(status='prepared', experiment_type='SIMULATION', case=case,
        catalog=catalog, truth=truth, settings=SETTINGS, sources=fingerprints(),
        original_file_hashes=original_hashes, verification=verification,
        start_source=str(ORIGINAL/'wrong_lsf_shape_result.json.gz'),
        start_policy='Each host uses only its own old successful full fixed-reference-LSF fit.',
        old_start_fits=starts, runs=[], requested_runs=12,
        calibration_parameters=[m['calibration_parameters'] for m in members],
        nu_grid=calibration['nu_grid'], calibration_id=saved['result']['calibration_id'],
        interpretation='Local starts inherited from prior data fits. No host selection or global completeness is established.',
        global_mode_completeness=False)
    ccd._save_gzip(out/'result.json.gz', row)
    return row, data, cf, catalog, tables, members


def run(out, prepare_only=False):
    row, data, cf, catalog, tables, members = prepare(out)
    if prepare_only:
        print(json.dumps(dict(status='prepared', exact_inputs=True,
                              reconstructed_objectives=12)), flush=True)
        return row
    started = time.monotonic()
    row['status'] = 'running'
    for member, model in zip(members, tables):
        for host_index, label in enumerate(catalog['source_ids']):
            start = np.asarray(row['old_start_fits'][label]['p'])
            attempts, failures = [], []
            local_started = time.monotonic()
            fit = ms._fit_with_continuation(dict(data, lsf_model=model), cf, catalog,
                host_index, label, 'cross_lsf_local_orbit', attempts, failures, 0,
                tuple(start[5:8]), SETTINGS['period_bounds'], SETTINGS['max_nfev'],
                SETTINGS['retry_max_nfev'], start=start)
            baseline = next(h['fit'] for h in member['result']['hosts'] if h['host'] == label)
            record = dict(member=member['index'], host=label, start=start,
                baseline_blind_fit=baseline, fit=fit, attempts=attempts,
                failed_attempts=failures,
                unresolved_failures=[f for f in failures if f['resolution'] == 'unresolved'],
                elapsed_seconds=time.monotonic()-local_started,
                baseline_objective=baseline['objective'], baseline_period_days=baseline['p'][5],
                baseline_a0_mas=baseline['a0_mas'], status='converged' if fit is not None else 'unresolved')
            if fit is not None:
                record.update(objective_difference_new_minus_blind=fit['objective']-baseline['objective'],
                              period_days=fit['p'][5], a0_mas=fit['a0_mas'])
            row['runs'].append(record)
            row['elapsed_seconds'] = time.monotonic()-started
            ccd._save_gzip(out/'result.json.gz', row)
            compact = {k: record[k] for k in ('member', 'host', 'status', 'baseline_period_days')}
            compact.update({k: record.get(k) for k in
                ('objective_difference_new_minus_blind', 'period_days', 'a0_mas')})
            print(json.dumps(mv.jsonable(compact), allow_nan=False), flush=True)
    row['status'] = 'completed'
    row['original_files_unchanged'] = all(ccd._sha(Path(p)) == digest
        for p, digest in row['original_file_hashes'].items())
    row['sources_unchanged'] = row['sources'] == fingerprints()
    if not row['original_files_unchanged'] or not row['sources_unchanged']:
        row['status'] = 'provenance_changed'
    ccd._save_gzip(out/'result.json.gz', row)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    result = run(args.out, args.prepare_only)
    if result['status'] not in ('prepared', 'completed'):
        raise SystemExit(1)
