"""Paired SIMULATION checks of one bounded numerical continuation.

Only the two declared saved scenes are allowed. Inputs and external catalog
must match their saved values exactly before fitting. Existing files remain
untouched. Resource limits are imposed by the caller's process wrapper.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import multi_source_ccd_validation as ccd
from gaiamock3plus.sample_fit import multi_source_validation as mv

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent/'work/window_multi_host_20261103'
SETTINGS = dict(period_bounds=(30., 2000.), n_candidates=3,
                max_nfev=200, retry_max_nfev=200)
CASES = {'stars4_host2': 'ccd8_v1', 'restored_catalog_star': 'restored_star_v1'}


def fingerprints():
    answer = ccd.fingerprints()
    own = 'sample_fit/multi_source_retry_validation.py'
    answer[own] = ccd._sha(ROOT/own)
    return answer


def compare_initial_calls(old, new):
    """Compare initial numerical trials independently of successful retries."""
    rows = []
    def compare(label, candidate_index, previous, current):
        row = dict(host=label, candidate_index=candidate_index,
                   both_present=previous is not None and current is not None)
        if row['both_present']:
            before, after = np.asarray(previous['p']), np.asarray(current['p'])
            row.update(exact_parameters=bool(np.array_equal(before, after)),
                max_abs_parameter_difference=float(np.max(np.abs(before-after))),
                old_objective=previous['objective'], new_objective=current['objective'],
                exact_objective=previous['objective'] == current['objective'],
                old_success=previous['success'], new_success=current['success'],
                old_nfev=previous.get('nfev'), new_nfev=current.get('nfev'))
        rows.append(row)
    compare(None, None, old['null'], new['null_attempts'][0]['fit'])
    for old_host, new_host in zip(old['hosts'], new['hosts']):
        if old_host['host'] != new_host['host']:
            raise ValueError('host identity order changed')
        initial = [a for a in new_host['attempts'] if a['continuation_of'] is None]
        if len(initial) != len(old_host['attempts']):
            raise ValueError('number of initial period trials changed')
        for i, (before, after) in enumerate(zip(old_host['attempts'], initial)):
            if list(before['period_start']) != list(after['period_start']):
                raise ValueError('initial period candidate changed')
            compare(old_host['host'], i, before['fit'], after['fit'])
    complete = len(old['hosts']) == len(new['hosts'])
    return dict(initial_calls=rows, host_list_complete=complete,
        all_initial_fits_exact=complete and all(r.get('exact_parameters', False)
            and r.get('exact_objective', False) for r in rows),
        null_continued=len(new['null_attempts']) > 1,
        interpretation='A continued null can change later host starts; inspect all initial-call comparisons.')


def run(out, identity, prepare_only=False):
    from gaiamock3plus.sample_fit.multi_source import search_hosts
    out.mkdir(parents=True, exist_ok=True)
    result_path = out/(identity+'_result.json.gz')
    input_path = out/(identity+'_data.npz')
    if result_path.exists() or input_path.exists():
        raise ValueError('use a fresh output directory or a not-yet-run case; never overwrite results')
    base = WORK/CASES[identity]
    original_result = base/(identity+'_result.json.gz')
    original_input = base/(identity+'_data.npz')
    source_hashes = {str(p): ccd._sha(p) for p in (original_result, original_input)}
    with gzip.open(original_result, 'rt') as stream:
        old = json.load(stream)
    case = old['case']
    if identity == 'stars4_host2':
        expected = next(c for c in ccd.design() if c['identity'] == identity)
    else:
        expected = dict(next(c for c in mv.design() if c['identity'] == 'missing_catalog_star'),
                        identity=identity, kind='matched')
    if case != expected:
        raise ValueError('saved case differs from declared paired design')
    cf = gm.read_in_C_functions()
    if identity == 'stars4_host2':
        data, catalog, truth, extra, _, _ = ccd.augment(case, cf)
    else:
        data, catalog, truth, extra = mv.generate(case, cf)
    available = dict(data, true_mean=extra['mean'], true_components=extra['components'],
        true_al_positions=extra['positions_al'], true_sky_x=truth['sky_orbit_x'],
        true_sky_y=truth['sky_orbit_y'])
    with np.load(original_input, allow_pickle=False) as saved:
        checked = list(saved.files)
        for key in checked:
            np.testing.assert_array_equal(available[key], saved[key])
    if ccd._json_hash(catalog) != ccd._json_hash(old['catalog']):
        raise ValueError('independent catalog changed')
    if ccd._json_hash(truth) != ccd._json_hash(old['truth']):
        raise ValueError('injected scene changed')
    for key, value in old['input_hashes'].items():
        if ccd._array_hash(data[key]) != value:
            raise ValueError('saved input hash disagrees: '+key)
    preserved = out/'paired_originals'
    preserved.mkdir(exist_ok=True)
    baseline_copy = preserved/(CASES[identity]+'_'+original_result.name)
    if baseline_copy.exists():
        raise ValueError('preserved baseline already exists; choose a fresh output directory')
    shutil.copyfile(original_result, baseline_copy)
    shutil.copyfile(original_input, input_path)
    row = dict(case=case, experiment_type='SIMULATION', status='prepared',
        truth=truth, catalog=catalog, settings=SETTINGS, sources=fingerprints(),
        scan_input_sha256=ccd._sha(mv.SCAN_INPUT),
        input_file=str(input_path), input_file_sha256=ccd._sha(input_path),
        input_hashes={k: ccd._array_hash(data[k]) for k in ccd.DATA_KEYS},
        verification=dict(exact_saved_arrays=checked, exact_catalog=True, exact_truth=True),
        baseline=dict(original_file_hashes=source_hashes, preserved_result=str(baseline_copy),
            search_status=old['search']['status'], chosen_host=old['search']['chosen_host'],
            ranking=old['search']['ranking'], failed_attempts=old['search']['failed_attempts']),
        scope='Selected existing numerical failures, fixed instrument, same photons and catalog. No host-error-rate calibration.')
    ccd._save_gzip(result_path, row)
    if prepare_only:
        print(json.dumps(dict(identity=identity, status='prepared', exact_inputs=True)), flush=True)
        return row
    started = time.monotonic()
    try:
        row['search'] = search_hosts(data, cf, catalog, seed=case['seed']+10000, **SETTINGS)
        row['comparison'] = compare_initial_calls(old['search'], row['search'])
        row['status'] = 'completed'
    except Exception as exc:
        row.update(status='exception', error=repr(exc), traceback=traceback.format_exc())
    row['elapsed_seconds'] = time.monotonic()-started
    row['original_files_unchanged'] = all(ccd._sha(Path(p)) == digest
        for p, digest in source_hashes.items())
    row['sources_unchanged'] = row['sources'] == fingerprints()
    if not row['original_files_unchanged'] or not row['sources_unchanged']:
        row['status'] = 'provenance_changed'
    ccd._save_gzip(result_path, row)
    search = row.get('search', {})
    print(json.dumps(mv.jsonable(dict(identity=identity, status=row['status'],
        search_status=search.get('status'), chosen_host=search.get('chosen_host'),
        failed_attempts=len(search.get('failed_attempts', [])),
        unresolved_failures=len(search.get('unresolved_failures', [])),
        elapsed_seconds=row['elapsed_seconds'])), allow_nan=False), flush=True)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', choices=tuple(CASES), required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    result = run(args.out, args.case, args.prepare_only)
    if result['status'] not in ('prepared', 'completed'):
        raise SystemExit(1)
