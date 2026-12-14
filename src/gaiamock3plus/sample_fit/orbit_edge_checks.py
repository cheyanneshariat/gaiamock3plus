"""Eight serial simulated orbital-edge checks with an explicit eight-trial design.

    OMP_NUM_THREADS=1 python sample_fit/orbit_edge_checks.py run NEW.jsonl --calibration CAL.npz --limit 1
    python sample_fit/orbit_edge_checks.py summary NEW.jsonl

Circular, high-eccentricity, annual-background and genuine partial-orbit cases
share the two existing scan histories. Numerical completion, period recovery and
scientific uncertainty validity are recorded separately. No population inference.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import warnings

os.environ['OMP_NUM_THREADS'] = '1'
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import readiness_validation as validation


def design():
    cases = [dict(scenario='circular', period=400., ecc=0., rho=100., f=.3),
             dict(scenario='high_eccentricity', period=400., ecc=.8, rho=100., f=.3),
             dict(scenario='annual_background', period=365.25, ecc=.3, rho=200., f=.15,
                  dplx=-4., pmra_rel=12., pmdec_rel=-7.),
             dict(scenario='partial_4000_days', period=4000., ecc=.3, rho=100., f=.3)]
    return [dict(case, scene='synthetic_light_contamination', a0=1.5, g_mag=15., window='1d',
                 geometry=geometry, seed=43000 + i, block='orbital_edges',
                 realization_id=f"orbit_edge_{case['scenario']}_g{geometry}_s{43000 + i}")
            for i, case in enumerate(cases) for geometry in range(2)]


def manifest(calibration):
    calibration = Path(calibration)
    settings = dict(n_candidates=2, n_rounds=2, period_range=[10., 10000.], max_nfev=600,
                    window_photometry=True, propagate_calibration=True,
                    calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest())
    sources = validation.source_fingerprint()
    sources[str(Path(__file__).resolve().relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = validation.make_manifest(design(), ['calibrated'], settings, sources)
    result.update(experiment='orbital_edge_checks_v1', calibration_path=str(calibration.resolve()),
                  interpretation='eight constructed scenarios, not an uncertainty-coverage certification',
                  edge_limits=['Circular truth has no separately measurable periastron phase.',
                               'Local Gaussian errors near e=0 require boundary/rank checks.',
                               'P=4000 d is compared with each actual observing baseline.',
                               'Partial-orbit completion is separate from five-percent period recovery.',
                               'All trials use 18-sample 1D windows and the stated empirical calibration.'])
    result['fingerprint'] = validation.digest({key: value for key, value in result.items() if key != 'fingerprint'})
    return result


def summarize(rows):
    result = dict(planned_attempts=8, recorded_attempts=len(rows), remaining_attempts=8 - len(rows),
                  status_counts=dict(Counter(row['status'] for row in rows)))
    short = [row for row in rows if row.get('partial_orbit_truth') is False]
    partial = [row for row in rows if row.get('partial_orbit_truth') is True]
    result.update(short_orbit_attempts=len(short), short_orbit_numerical_success=sum(row['status'] == 'success' for row in short),
                  short_orbit_period_within_five_percent=sum(bool(row.get('correct_period')) for row in short),
                  partial_orbit_attempts=len(partial), partial_orbit_numerical_success=sum(row['status'] == 'success' for row in partial),
                  partial_orbit_period_ratios=[dict(realization_id=row['realization_id'],
                                                   injected=row.get('true_period_over_baseline'),
                                                   fitted=row.get('fitted_period_over_baseline')) for row in partial],
                  warning_occurrences=sum(item['count'] for row in rows for item in row.get('warnings', [])),
                  interpretation='partial-orbit fits are not accepted or rejected by five-percent period recovery')
    return validation.finite_json(result)


def run(output, calibration, limit=None):
    output, calibration = Path(output), Path(calibration)
    plan = manifest(calibration)
    done = validation.prepare_output(output, plan)
    c_funcs = gm.read_in_C_functions()
    attempted = 0
    for case in plan['design']:
        if (case['realization_id'], 'calibrated') in done:
            continue
        if limit is not None and attempted >= limit:
            break
        started = time.monotonic()
        row = dict(realization_id=case['realization_id'], fitter='calibrated', config=case,
                   fingerprint=plan['fingerprint'], simulation_only=True)
        captured = []
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always')
                data, truth, auxiliary = validation.make_scene(case, c_funcs)
                baseline = float(np.ptp(data['t']) * 365.25)
                row.update(truth=truth, prior=auxiliary['prior'], n_transits=auxiliary['n_transits'],
                           scan_sha256=auxiliary['scan_sha256'], n_samples_al=int(data['counts'].shape[-1]),
                           observing_baseline_days=baseline, true_period_over_baseline=truth['P'] / baseline,
                           partial_orbit_truth=bool(truth['P'] > baseline))
                fitted, best, _ = validation.fit_scene(data, truth, auxiliary, 'calibrated', c_funcs,
                                                       plan['settings'], str(calibration.resolve()))
                row.update(fitted)
                if best is not None:
                    index = gs.NAMES.index('ecc')
                    phase_index = gs.NAMES.index('phi_p')
                    row.update(fitted_eccentricity=float(best['p'][index]), local_eccentricity_sigma=float(best['errors'][index]),
                               local_periastron_phase_sigma=float(best['errors'][phase_index]),
                               fitted_period_over_baseline=float(best['p'][gs.NAMES.index('P')]) / baseline)
                if case['ecc'] == 0:
                    row['phase_uncertainty_status'] = 'circular_truth_periastron_phase_is_not_an_independent_orbital_measurement'
                    row['profile_or_nonsingular_elements_required'] = True
                if row['partial_orbit_truth']:
                    row['period_uncertainty_status'] = 'partial_arc_local_period_and_a0_errors_require_profile_or_joint_uncertainty'
                    row['profile_or_nonsingular_elements_required'] = True
        except validation.UnsupportedScenario as error:
            row.update(status='unsupported', message=str(error), error_type=type(error).__name__)
        except Exception as error:
            row.update(status='exception', message=str(error), error_type=type(error).__name__, traceback=traceback.format_exc())
        warning_counts = Counter((item.category.__name__, str(item.message)) for item in captured)
        row['warnings'] = [dict(category=category, message=message, count=count)
                           for (category, message), count in sorted(warning_counts.items())]
        row['elapsed_seconds'] = time.monotonic() - started
        row = validation.finite_json(row)
        with output.open('a') as handle:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
        attempted += 1
        print(f"{case['realization_id']}: {row['status']}; true P/span={row.get('true_period_over_baseline')}; "
              f"fitted P/span={row.get('fitted_period_over_baseline')}; {row['elapsed_seconds']:.1f}s", flush=True)
    rows = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    return summarize(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    running = sub.add_parser('run')
    running.add_argument('output', type=Path)
    running.add_argument('--calibration', type=Path, required=True)
    running.add_argument('--limit', type=int)
    summary = sub.add_parser('summary')
    summary.add_argument('output', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'run':
        if not args.calibration.is_file() or (args.limit is not None and args.limit < 1):
            parser.error('An existing calibration file and a positive limit are required')
        result = run(args.output, args.calibration, args.limit)
    else:
        sidecar = json.loads(Path(str(args.output) + '.design.json').read_text())
        if sidecar.get('experiment') != 'orbital_edge_checks_v1' or sidecar['planned_attempts'] != 8:
            parser.error('Expected the eight-trial orbital-edge design sidecar')
        rows = [json.loads(line) for line in args.output.read_text().splitlines()] if args.output.exists() else []
        result = summarize(rows)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
