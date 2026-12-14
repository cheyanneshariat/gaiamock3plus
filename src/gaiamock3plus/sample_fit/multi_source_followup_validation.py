"""Bounded fresh unknown-host SIMULATION diagnostics, with every case retained.

Nine balanced signal scenes and three separate controls reuse the saved scan
geometry. Raw reference profiles generate photons independently of the fitted
scene prediction. This small design cannot calibrate a population error rate.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import psutil
import scipy

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus.sample_fit.multi_source_validation import SCAN_INPUT, jsonable

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'fresh-host-followup-v1'
SETTINGS = dict(period_bounds=(30., 2000.), n_candidates=3, max_nfev=200,
                retry_max_nfev=200)
DATA_KEYS = ('t', 'psi', 'plx_factor', 'x', 'counts', 'sigma', 'fov')


def design():
    fluxes = ((.15, .45), (.45, 1.5), (1.5, .15))
    cases = []
    for si, separation in enumerate((45., 110., 185.)):
        for host in range(3):
            fi = (si+host) % 3
            cases.append(dict(identity=f'fresh_s{int(separation)}_host{host}',
                kind='matched', n_stars=3, host=host, separation_mas=separation,
                flux_ratios=list(fluxes[fi]), flux_regime=fi))
    cases.extend([
        dict(identity='fresh_null', kind='null', n_stars=3, host=None,
             separation_mas=110., flux_ratios=[.45, 1.5]),
        dict(identity='fresh_ambiguous', kind='symmetric', n_stars=2, host=1,
             separation_mas=0., flux_ratios=[1.]),
        dict(identity='fresh_wrong_lsf', kind='lsf_mismatch', n_stars=3, host=1,
             separation_mas=110., flux_ratios=[.45, 1.5])])
    return [dict(case, seed=1065000+i, n_ccd=4, period_days=430., a0_mas=1.5)
            for i, case in enumerate(cases)]


def scientific_design():
    return jsonable(dict(version=VERSION, cases=design(), settings=SETTINGS,
        planned_denominators=dict(matched_signals=9, null_control=1,
            ambiguity_control=1, wrong_lsf_control=1, all_scenes=12),
        period_accuracy_definition='absolute relative period error < 0.05; descriptive only',
        amplitude_definition='signed and relative a0 error; local sigma conditional on host and LSF',
        reporting='correct/wrong/withheld/resource_stopped/exception/pending kept separate; all planned cases remain in denominator; controls separate',
        geometry='32 epochs sampled from existing saved geometry; four independent simulated CCDs per transit',
        balance='3 separations x 3 hosts; flux regimes rotated as (separation_index+host)%3; not a full factorial',
        controls='null; exact coincident equal-color equal-flux exchange symmetry; 2.5 percent profile component displaced +30 mas',
        independence='separate deterministic pointing/external/photon streams; independent external measurements; no truth starts',
        scope='SIMULATION; known source list; one binary; fixed colors and relative flux; idealized 1D windows; no AC loss, gating, shared CCD errors or population claims'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_hash(value):
    array = np.asarray(value)
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(str(array.shape).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def fingerprints():
    names = ['sample_fit/multi_source.py', 'sample_fit/multi_source_validation.py',
        'sample_fit/multi_source_followup_validation.py', 'gaiamock_samples.py',
        'gaiamock.py', 'gaiamock_tertiary.py', 'kepler_solve_astrometry.so',
        'data/gaia_edr3_lsf_digitized.csv', 'data/gaia_edr3_lsf_basis_digitized.csv']
    return {name: _sha(ROOT/name) for name in names}


def _save_json(path, value):
    partial = path.with_name(path.name+'.partial')
    partial.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False)+'\n')
    partial.replace(path)


def _save_gzip(path, value):
    partial = path.with_name(path.name+'.partial')
    with gzip.open(partial, 'wt') as stream:
        json.dump(jsonable(value), stream, allow_nan=False)
    partial.replace(path)


def _read_gzip(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def generate(case, c_funcs):
    """Independent raw-profile photon generation; no fitted predictor is called."""
    with np.load(SCAN_INPUT, allow_pickle=False) as old:
        take = np.unique(np.linspace(0, len(old['t'])-1, 32).round().astype(int))
        t, psi, pf = [old[name][take] for name in ('t', 'psi', 'plx_factor')]
    n = case['n_stars']
    relatives = np.array([[0., 0., 2., -1., -2., 0.],
                          [0., 0., -1.5, 2.5, 1., 0.]])[:n-1]
    angles = np.deg2rad([25., 145.])[:n-1]
    relatives[:, :2] = case['separation_mas']*np.column_stack((np.cos(angles), np.sin(angles)))
    relatives[:, 5] = np.log10(case['flux_ratios'])
    colors = np.array([1.48, 1.36, 1.60])[:n]
    if case['kind'] == 'symmetric':
        relatives[:] = 0.
        colors[:] = 1.48
    seed = case['seed']
    pointing = np.random.default_rng(np.random.SeedSequence([seed, 101]))
    external = np.random.default_rng(np.random.SeedSequence([seed, 102]))
    photon = np.random.default_rng(np.random.SeedSequence([seed, 103]))
    base = np.array([0., 0., 5., 3., -4.])
    center = (base[0]+base[3]*t)*np.sin(psi)+(base[1]+base[4]*t)*np.cos(psi)+base[2]*pf
    centers = center[:, None]+pointing.normal(0., 20., (len(t), case['n_ccd']))
    x = centers[..., None]+(np.arange(18)-8.5)*gs.PIX
    fov = gs.fov_from_times(t)
    scale = gs.counts_for_g(15., n_samples=18)
    host = case['host']
    if host is None:
        ox, oy = np.zeros_like(t), np.zeros_like(t)
    else:
        ox, oy = gt.keplerian_relative_orbit(t, case['period_days'], 110., .3,
                                            .7, 1.1, 2.2, case['a0_mas'], c_funcs)
    components, positions = [], []
    for j, rel in enumerate(np.vstack((np.zeros(6), relatives))):
        ra = base[0]+rel[0]+(base[3]+rel[2])*t
        dec = base[1]+rel[1]+(base[4]+rel[3])*t
        if j == host:
            ra, dec = ra+ox, dec+oy
        al = ra*np.sin(psi)+dec*np.cos(psi)+(base[2]+rel[4])*pf
        positions.append(al)
        profile = gs.gaia_profile(x, al[:, None, None], colors[j], fov[:, None, None])
        if case['kind'] == 'lsf_mismatch':
            shifted = gs.gaia_profile(x, al[:, None, None]+30., colors[j], fov[:, None, None])
            profile = .975*profile+.025*shifted
        components.append(scale*10.**rel[5]*profile)
    mean = np.sum(components, axis=0)+20.
    counts = photon.poisson(mean)+gs.READ_NOISE*photon.normal(size=mean.shape)
    errors = np.array([3., 3., .3, .3, .4, .08])
    absolute = external.normal(size=(n, 6))*errors
    measured = relatives+absolute[1:]-absolute[0]
    if case['kind'] == 'symmetric':
        measured = relatives.copy()
    covariance = np.kron(np.eye(n-1)+np.ones((n-1, n-1)), np.diag(errors**2))
    catalog = dict(source_ids=[f'star{j}' for j in range(n)], nu=colors,
        mean=measured, covariance=covariance,
        measurement_origin='independent simulated baseline relative astrometry and G light ratios',
        position_convention='orbit-center offsets at native reference epoch; no epoch imaging constraint',
        common_reference='source0; full covariance includes shared reference errors')
    data = dict(t=t, psi=psi, plx_factor=pf, x=x, counts=counts,
        sigma=np.sqrt(mean+gs.READ_NOISE**2), fov=fov, background=20., window='1d',
        n_samples=18, n_neighbors=n-1, nu=colors, lsf_model=gs.lsf_model('gaia_edr3', n_modes=0))
    truth = dict(host=host, source_ids=catalog['source_ids'],
        period_days=None if host is None else case['period_days'],
        a0_mas=0. if host is None else case['a0_mas'], relative_parameters=relatives,
        nu=colors, base_astrometry=base, n_transits=len(t), n_ccd=case['n_ccd'],
        n_stars_generated=n, n_samples=18, reference0_g_mag=15.,
        injected_orbit=dict(Tp_days=110., eccentricity=.3, omega=.7, inc=1.1, w=2.2),
        symmetric_external_constraints=case['kind']=='symmetric',
        lsf_mismatch_fraction=.025 if case['kind']=='lsf_mismatch' else 0.,
        lsf_mismatch_offset_mas=30., shared_CCD_noise=False,
        noise_assumption='independent Poisson and read noise; sigma supplied from true mean')
    extra = dict(true_mean=mean, true_components=np.array(components),
                 true_al_positions=np.array(positions), true_sky_x=ox, true_sky_y=oy)
    return data, catalog, truth, extra


def prepare(case, out):
    path = out/(case['identity']+'_data.npz')
    result_path = out/(case['identity']+'_result.json.gz')
    if path.exists() or result_path.exists():
        raise ValueError('preparation would overwrite retained inputs or outcomes')
    data, catalog, truth, extra = generate(case, gm.read_in_C_functions())
    np.savez_compressed(path, **{key: data[key] for key in DATA_KEYS}, **extra)
    row = dict(case=case, experiment_type='SIMULATION', status='prepared',
        truth=truth, catalog=catalog, input_file=str(path), input_file_sha256=_sha(path),
        input_hashes={key: _array_hash(data[key]) for key in DATA_KEYS},
        sources=fingerprints(), settings=SETTINGS,
        streams=dict(pointing=[case['seed'], 101], external=[case['seed'], 102],
                     photon_and_read=[case['seed'], 103]))
    _save_gzip(result_path, row)
    return row


def load_inputs(row):
    if _sha(row['input_file']) != row['input_file_sha256']:
        raise ValueError('saved photon file changed')
    with np.load(row['input_file'], allow_pickle=False) as raw:
        data = {key: raw[key].copy() for key in DATA_KEYS}
    if {key: _array_hash(data[key]) for key in DATA_KEYS} != row['input_hashes']:
        raise ValueError('saved input arrays changed')
    catalog = dict(row['catalog'])
    for name in ('nu', 'mean', 'covariance'):
        catalog[name] = np.asarray(catalog[name])
    data.update(background=20., window='1d', n_samples=18,
        n_neighbors=len(catalog['source_ids'])-1, nu=catalog['nu'],
        lsf_model=gs.lsf_model('gaia_edr3', n_modes=0))
    return data, catalog


def worker(out, identity):
    from gaiamock3plus.sample_fit.multi_source import search_hosts
    path = out/(identity+'_result.json.gz')
    row = _read_gzip(path)
    if row['status'] != 'prepared':
        raise ValueError('worker can only consume a prepared case')
    started = time.monotonic()
    try:
        if row['sources'] != fingerprints():
            raise ValueError('source fingerprints changed after preparation')
        data, catalog = load_inputs(row)
        row['search'] = search_hosts(data, gm.read_in_C_functions(), catalog,
            seed=row['case']['seed']+10000, **row['settings'])
        row['status'] = 'completed'
    except Exception as exc:
        row.update(status='exception', error=repr(exc), traceback=traceback.format_exc())
    row['elapsed_seconds'] = time.monotonic()-started
    _save_gzip(path, row)


def monitored_worker(out, case, seconds, rss_mib):
    path = out/(case['identity']+'_result.json.gz')
    row = _read_gzip(path) if path.exists() else prepare(case, out)
    if row['status'] != 'prepared':
        return row
    env = os.environ.copy()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    command = [sys.executable, '-m', 'sample_fit.multi_source_followup_validation',
               '--out', str(out), '--worker', case['identity']]
    started = time.monotonic()
    child = subprocess.Popen(command, cwd=ROOT, env=env)
    process = psutil.Process(child.pid)
    try:
        process.nice(10)
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        pass
    peak, reason = 0, None
    try:
        while child.poll() is None:
            rss = 0
            try:
                family = [process]+process.children(recursive=True)
                for proc in family:
                    try:
                        rss += proc.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                pass
            peak = max(peak, rss)
            if rss > rss_mib*1024**2:
                reason = f'owned worker exceeded {rss_mib} MiB RSS'
            elif time.monotonic()-started >= seconds:
                reason = f'owned worker reached {seconds} second time limit'
            if reason:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                break
            time.sleep(.25)
    except BaseException:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        raise
    code = child.wait()
    row = _read_gzip(path)
    if reason or row['status'] == 'prepared':
        row.update(status='resource_stopped' if reason else 'worker_failed',
                   error=reason or f'owned worker exited {code} without saving')
    row['worker_resources'] = dict(command=command, worker_pid=child.pid,
        elapsed_seconds=time.monotonic()-started, peak_family_rss_bytes=peak,
        exit_code=code, stop_reason=reason, time_limit_seconds=seconds,
        rss_limit_mib=rss_mib, omp_threads=1, blas_threads=1)
    _save_gzip(path, row)
    return row


def outcome(row):
    """Do not turn a numerical failure, unavailable fit or control into recovery."""
    case, search = row['case'], row.get('search', {})
    result = dict(identity=case['identity'], kind=case['kind'], status=row['status'],
        search_status=search.get('status'), chosen_host=search.get('chosen_host'))
    if row['status'] != 'completed':
        result['host_outcome'] = row['status']
        return result
    truth_label = None if case['host'] is None else f"star{case['host']}"
    chosen = search.get('chosen_host')
    result['host_outcome'] = ('withheld' if chosen is None else
                              'correct' if chosen == truth_label else 'wrong')
    for label, target in [('true_host', truth_label),
                          ('best_host', search.get('ranking', [{}])[0].get('host') if search.get('ranking') else None)]:
        fit = next((h.get('fit') for h in search.get('hosts', []) if h['host'] == target), None)
        if fit is None:
            result[label+'_fit'] = None
            continue
        metrics = dict(host=target, success=fit.get('success'), period_days=fit['p'][5],
            a0_mas=fit['a0_mas'], conditional_sigma_a0_mas=fit.get('sigma_a0_mas'),
            objective=fit['objective'])
        if case['host'] is not None:
            metrics.update(period_relative_error=(fit['p'][5]-case['period_days'])/case['period_days'],
                period_within_5_percent=abs(fit['p'][5]/case['period_days']-1.) < .05,
                a0_error_mas=fit['a0_mas']-case['a0_mas'],
                a0_relative_error=fit['a0_mas']/case['a0_mas']-1.)
        result[label+'_fit'] = metrics
    return result


def summarize(rows):
    by_id = {row['case']['identity']: row for row in rows}
    assessments = [outcome(by_id[case['identity']]) if case['identity'] in by_id else
        dict(identity=case['identity'], kind=case['kind'], status='pending', host_outcome='pending')
        for case in design()]
    totals = {}
    for kind in ('matched', 'null', 'symmetric', 'lsf_mismatch'):
        group = [row for row in assessments if row['kind'] == kind]
        counts = {key: sum(row['host_outcome'] == key for row in group)
                  for key in ('correct', 'wrong', 'withheld', 'resource_stopped', 'exception', 'worker_failed', 'prepared', 'pending')}
        true_fits = [row['true_host_fit'] for row in group if row.get('true_host_fit')]
        totals[kind] = dict(planned_denominator=len(group), outcomes=counts,
            true_host_fits_available=len(true_fits),
            true_host_period_within_5_percent=sum(f.get('period_within_5_percent', False) for f in true_fits))
    return dict(groups=totals, cases=assessments,
        interpretation='descriptive conditional tests; no calibrated host probabilities, completeness, amplitude coverage or population rates')


def run(out, limit=1, seconds=180., rss_mib=1024.):
    if limit < 1 or not 0 < seconds <= 180 or not 0 < rss_mib <= 1024:
        raise ValueError('positive limits required; at most 180 s and 1024 MiB per worker')
    out.mkdir(parents=True, exist_ok=True)
    config = jsonable(dict(scientific_design(), sources=fingerprints(),
        scan_input=str(SCAN_INPUT), scan_sha256=_sha(SCAN_INPUT),
        python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
        time_limit_seconds=seconds, rss_limit_mib=rss_mib))
    manifest = out/'design.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError('sources/design changed; use a new versioned output directory')
    if not manifest.exists():
        _save_json(manifest, config)
    for name, digest in config['sources'].items():
        if name.endswith('.so'):
            continue
        target = out/'frozen_sources'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and _sha(target) != digest:
            raise ValueError('frozen source changed: '+name)
        if not target.exists():
            shutil.copyfile(ROOT/name, target)
    rows, attempted = [], 0
    for case in design():
        path = out/(case['identity']+'_result.json.gz')
        row = _read_gzip(path) if path.exists() else None
        if (row is None or row['status'] == 'prepared') and attempted < limit:
            try:
                row = monitored_worker(out, case, seconds, rss_mib)
            except Exception as exc:
                row = row or dict(case=case, experiment_type='SIMULATION')
                row.update(status='exception', error=repr(exc), traceback=traceback.format_exc())
                _save_gzip(path, row)
            attempted += 1
            print(case['identity'], row['status'], row.get('search', {}).get('status'), flush=True)
        if row is not None:
            rows.append(row)
        # Rebuild the compact ledger atomically from durable outcomes. A crash
        # between worker completion and ledger save cannot trigger a second fit.
        partial = out/'results.jsonl.partial'
        partial.write_text(''.join(json.dumps(jsonable({k: v for k, v in r.items() if k != 'search'}), allow_nan=False)+'\n' for r in rows))
        partial.replace(out/'results.jsonl')
        _save_json(out/'summary.json', summarize(rows))
    return summarize(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1)
    parser.add_argument('--worker')
    parser.add_argument('--time-limit-seconds', type=float, default=180.)
    parser.add_argument('--rss-limit-mib', type=float, default=1024.)
    parser.add_argument('--freeze-design-only', action='store_true')
    args = parser.parse_args()
    destination = args.out.resolve()
    if args.freeze_design_only:
        destination.mkdir(parents=True, exist_ok=True)
        path = destination/'FRESH_DESIGN.json'
        config = scientific_design()
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError('scientific design already frozen differently')
        if not path.exists():
            _save_json(path, config)
    elif args.worker:
        worker(destination, args.worker)
    else:
        run(destination, args.limit, args.time_limit_seconds, args.rss_limit_mib)
