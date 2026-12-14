"""Fixed conditional Gaia-window sensitivity illustrations, 86 realizations.

    python sample_fit/sensitivity_grid.py plan NEW_DESIGN.json
    python sample_fit/sensitivity_grid.py run NEW_RESULTS.jsonl --calibration CALIB.npz --limit 2
    python sample_fit/sensitivity_grid.py run NEW_RESULTS.jsonl --calibration CALIB.npz
    python sample_fit/sensitivity_grid.py summary RESULTS.jsonl

This reuses the frozen readiness simulator and fit interface. It performs no
training, changes no production defaults, and estimates no population selection
function. Each cell has one realization at each of two fixed GaiaMock scan
geometries. Count recovery as 0, 1 or 2, never as a calibrated completeness.
Only scalar results are saved by default. Run serially after the root resource
check; --limit bounds new attempts and preserves the complete denominator.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gaiamock3plus.sample_fit import readiness_validation as rv

VERSION = 'conditional-sensitivity-grid-v1'
GROUPS = ('separation_flux', 'amplitude', 'magnitude_amplitude')
SEPARATIONS_MAS = (30.0, 50.0, 100.0, 300.0, 800.0)
FLUX_RATIOS = (0.01, 0.05, 0.2, 0.8)
AMPLITUDES_MAS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0)
MAGNITUDES = (13.5, 15.0, 17.5)
MAGNITUDE_AMPLITUDES_MAS = (0.1, 0.2, 0.4, 0.8, 1.5)


def design():
    """Return every planned draw, including nulls and overlapping settings.

    All scenes have P=400 d, e=0.3, host parallax 5 mas, one prescribed linear
    contaminant, and digitized EDR3 profiles. Colors and imaging-prior errors
    follow readiness.make_scene. Group-specific seeds make overlapping physical
    settings distinct draws. They are still conditional illustrations.
    """
    rows = []
    for rho in SEPARATIONS_MAS:
        for flux in FLUX_RATIOS:
            for geometry in range(2):
                rows.append(dict(grid_group='separation_flux', rho=rho, f=flux, a0=1.5,
                                 g_mag=15.0, geometry=geometry, seed=43000))
    for amplitude in AMPLITUDES_MAS:
        for geometry in range(2):
            rows.append(dict(grid_group='amplitude', rho=100.0, f=0.3, a0=amplitude,
                             g_mag=15.0, geometry=geometry, seed=44000))
    for magnitude in MAGNITUDES:
        for amplitude in MAGNITUDE_AMPLITUDES_MAS:
            for geometry in range(2):
                rows.append(dict(grid_group='magnitude_amplitude', rho=100.0, f=0.3, a0=amplitude,
                                 g_mag=magnitude, geometry=geometry, seed=45000))
    for row in rows:
        row.update(scene='synthetic_linear_light_contamination', period=400.0,
                   block='conditional_grid', scenario='grid_' + row['grid_group'])
        row['realization_id'] = (f"grid_{row['grid_group']}_rho{row['rho']:g}_f{row['f']:g}"
                                 f"_a0{row['a0']:g}_G{row['g_mag']:g}_g{row['geometry']}_s{row['seed']}")
    return rows


def source_fingerprint():
    sources = rv.source_fingerprint()
    sources['sample_fit/sensitivity_grid.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return sources


def make_manifest(rows, settings, sources):
    manifest = rv.make_manifest(rows, ['calibrated'], settings, sources)
    manifest['version'] = VERSION
    manifest['quantity'] = 'conditional individual recovery and local uncertainty; no completeness inference'
    manifest['grid_groups'] = dict(Counter(row['grid_group'] for row in rows))
    manifest['per_cell_denominator'] = 2
    manifest['histories'] = [{'geometry': index, 'ra_deg': ra, 'dec_deg': dec}
                             for index, (ra, dec) in enumerate(rv.GEOMETRIES)]
    manifest['fixed_assumptions'] = dict(period_days=400.0, eccentricity=0.3, parallax_mas=5.0,
                                       neighbor_motion='linear', true_dplx_mas=0.0,
                                       fit_dplx=True, true_lsf='digitized_EDR3', window='1d',
                                       imaging_position_sigma_mas=5.0, imaging_log_flux_sigma='0.2/ln(10)',
                                       photometry_truth='constant source flux/background per window')
    manifest['limitations'].append('Only two illustrative scan geometries per grid cell; recoveries are counts out of two, not completeness.')
    manifest.pop('fingerprint')
    manifest['fingerprint'] = rv.digest(manifest)
    return manifest


def summarize(rows, manifest):
    result = rv.summarize(rows, manifest['planned_attempts'], ['calibrated'])
    keyed = {row['realization_id']: row for row in rows}
    grouped = {}
    for group in GROUPS:
        cases = [case for case in manifest['design'] if case['grid_group'] == group]
        attempted = [keyed[case['realization_id']] for case in cases if case['realization_id'] in keyed]
        grouped[group] = dict(planned=len(cases), attempted=len(attempted),
                              statuses=dict(Counter(row['status'] for row in attempted)),
                              correct_period=sum(row.get('correct_period', False) and row['status'] == 'success' for row in attempted),
                              orbit_detections=sum(row.get('detected_orbit', False) and row['status'] == 'success' for row in attempted))
    result['conditional_grid_groups'] = grouped
    result['interpretation'] = 'Individual conditional realizations; no completeness or population-rate estimate.'
    return result


def run(args):
    import numpy as np
    import scipy
    from gaiamock3plus import gaiamock as gm
    calibration = Path(args.calibration).expanduser().resolve()
    settings = dict(n_candidates=args.n_candidates, n_rounds=args.n_rounds,
                    period_range=[10.0, 10000.0], max_nfev=args.max_nfev,
                    window_photometry=args.window_photometry, propagate_calibration=args.propagate_calibration,
                    calibration_path=str(calibration), calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),
                    runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                 omp_threads=os.environ['OMP_NUM_THREADS'], blas_threads=1))
    manifest = make_manifest(design(), settings, source_fingerprint())
    done = rv.prepare_output(args.output, manifest)
    output = Path(args.output)
    previous = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    n_saved_examples = sum('example_path' in row for row in previous)
    c_funcs = gm.read_in_C_functions()
    n_attempted = 0
    for case in manifest['design']:
        if args.group and case['grid_group'] not in args.group:
            continue
        if (case['realization_id'], 'calibrated') in done:
            continue
        if args.limit is not None and n_attempted >= args.limit:
            break
        start = time.monotonic()
        row = dict(realization_id=case['realization_id'], fitter='calibrated', config=case,
                   fingerprint=manifest['fingerprint'], source_hash=rv.digest(manifest['source_hashes']),
                   simulation_only=True, fit_settings=rv.photometry_settings({}, settings['window_photometry']))
        try:
            data, truth, auxiliary = rv.make_scene(case, c_funcs)
            row.update(truth=truth, prior=auxiliary['prior'], n_transits=auxiliary['n_transits'],
                       scan_sha256=auxiliary['scan_sha256'])
            row['fit_settings'] = rv.photometry_settings(auxiliary['prior'], settings['window_photometry'])
            fitted, best, fitting_data = rv.fit_scene(data, truth, auxiliary, 'calibrated', c_funcs, settings, str(calibration))
            row.update(fitted)
            if args.examples and n_saved_examples < args.max_examples and row['status'] == 'success':
                folder = Path(args.examples).expanduser().resolve()
                folder.mkdir(parents=True, exist_ok=True)
                example = folder / f"{case['realization_id']}_calibrated.npz"
                try:
                    rv.save_example(example, fitting_data, truth, auxiliary, best, c_funcs)
                    row['example_path'] = str(example)
                    n_saved_examples += 1
                except Exception as error:
                    row['example_error'] = str(error)
        except rv.UnsupportedScenario as error:
            row.update(status='unsupported', error_type=type(error).__name__, error=str(error))
        except Exception as error:
            row.update(status='error', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(limit=5))
        row['elapsed_seconds'] = time.monotonic() - start
        with output.open('a') as handle:
            handle.write(rv.canonical_json(rv.finite_json(row)) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        print(f"{case['realization_id']}: {row['status']} ({row['elapsed_seconds']:.1f} s)", flush=True)
        n_attempted += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan')
    p.add_argument('output')
    p = sub.add_parser('run')
    p.add_argument('output')
    p.add_argument('--calibration', required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--group', choices=GROUPS, action='append')
    p.add_argument('--n-candidates', type=int, default=2)
    p.add_argument('--n-rounds', type=int, default=2)
    p.add_argument('--max-nfev', type=int, default=600)
    p.add_argument('--window-photometry', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--propagate-calibration', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--examples', help='Optional compact examples directory; no examples are written by default.')
    p.add_argument('--max-examples', type=int, default=2)
    p = sub.add_parser('summary')
    p.add_argument('output')
    args = parser.parse_args(argv)
    if args.command == 'plan':
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as handle:
            json.dump(dict(version=VERSION, design=design(), per_cell_denominator=2,
                           interpretation='Conditional illustrations, not completeness.'), handle, indent=2)
            handle.write('\n')
    elif args.command == 'run':
        if args.limit is not None and args.limit < 1:
            parser.error('--limit must be positive.')
        if min(args.n_candidates, args.n_rounds, args.max_nfev) < 1 or args.max_examples < 0:
            parser.error('Search bounds must be positive and example count nonnegative.')
        run(args)
    else:
        manifest = json.loads(Path(str(args.output) + '.design.json').read_text())
        rows = [json.loads(line) for line in Path(args.output).read_text().splitlines()]
        print(json.dumps(summarize(rows, manifest), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
