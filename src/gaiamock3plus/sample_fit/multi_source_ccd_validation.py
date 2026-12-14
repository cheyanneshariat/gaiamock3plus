"""Paired two-to-eight CCD SIMULATION check for faint four-source hosts.

The original two CCDs, catalog measurements, epochs and physical scene are
retained exactly. Six independent CCD pointings and photon/read-noise draws
are appended using declared new streams. This tests additional conditional
image information with a fixed true LSF, fixed calibration, constant flux and
no AC throughput. Four selected scenes cannot establish population rates.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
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
from gaiamock3plus.sample_fit import multi_source_validation as validation

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent/'work/window_multi_host_20261103'
SETTINGS = dict(period_bounds=(30., 2000.), n_candidates=3, max_nfev=200)
DATA_KEYS = ('t', 'psi', 'plx_factor', 'x', 'counts', 'sigma', 'fov')
VERSION = 'paired-ccd8-v1'


def design():
    selected = [dict(c) for c in validation.design()
                if c['identity'] in ('stars4_host1', 'stars4_host2', 'stars4_host3')]
    if len(selected) != 3:
        raise ValueError('original three paired cases are unavailable')
    selected.append(dict(identity='null_four_sources_ccd8', n_stars=4,
                         host=None, kind='null', seed=1062000))
    return selected


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_hash(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def _json_hash(value):
    return hashlib.sha256(json.dumps(validation.jsonable(value), sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def fingerprints():
    answer = validation.fingerprints()
    own = 'sample_fit/multi_source_ccd_validation.py'
    answer[own] = _sha(ROOT/own)
    return answer


def augment(case, cf):
    """Regenerate the original scene, then append six raw-profile CCDs."""
    data, catalog, truth, extra = validation.generate(case, cf)
    if truth['n_ccd'] != 2 or data['counts'].shape[1] != 2:
        raise ValueError('paired augmentation requires exactly two original CCDs')
    if case['kind'] not in ('matched', 'null') or truth['n_stars_generated'] != 4:
        raise ValueError('this bounded comparison supports four-source matched/null scenes only')
    prefix = {key: np.array(data[key], copy=True) for key in DATA_KEYS}
    base_extra = {key: np.array(value, copy=True) for key, value in extra.items()}
    seed = case['seed']
    pointing = np.random.default_rng(np.random.SeedSequence([seed, 104]))
    photon = np.random.default_rng(np.random.SeedSequence([seed, 105]))
    t, psi, pf = [np.asarray(data[key]) for key in ('t', 'psi', 'plx_factor')]
    ra, dec, plx, pmra, pmdec = truth['base_astrometry']
    center = (ra+pmra*t)*np.sin(psi)+(dec+pmdec*t)*np.cos(psi)+plx*pf
    centers = center[:, None]+pointing.normal(0., 20., (len(t), 6))
    x = centers[..., None]+(np.arange(truth['n_samples'])-(truth['n_samples']-1)/2)*gs.PIX
    reference_counts = gs.counts_for_g(15., n_samples=truth['n_samples'])
    if reference_counts != truth['n_counts_reference_per_ccd']:
        raise ValueError('reference-star photon budget changed')
    relatives = np.vstack((np.zeros(6), truth['relative_parameters']))
    components = np.stack([reference_counts*10.**rel[5]*gs.gaia_profile(
        x, extra['positions_al'][j, :, None, None], truth['nu'][j],
        data['fov'][:, None, None]) for j, rel in enumerate(relatives)])
    mean = np.sum(components, axis=0)+20.
    counts = photon.poisson(mean)+gs.READ_NOISE*photon.normal(size=mean.shape)
    sigma = np.sqrt(mean+gs.READ_NOISE**2)
    for name, extension in [('x', x), ('counts', counts), ('sigma', sigma)]:
        data[name] = np.concatenate((data[name], extension), axis=1)
        np.testing.assert_array_equal(data[name][:, :2], prefix[name])
    for name in ('t', 'psi', 'plx_factor', 'fov'):
        np.testing.assert_array_equal(data[name], prefix[name])
    extra['mean'] = np.concatenate((extra['mean'], mean), axis=1)
    extra['components'] = np.concatenate((extra['components'], components), axis=2)
    np.testing.assert_array_equal(extra['mean'][:, :2], base_extra['mean'])
    np.testing.assert_array_equal(extra['components'][:, :, :2], base_extra['components'])
    truth['n_ccd'] = 8
    return data, catalog, truth, extra, prefix, base_extra


def verify_originals(case, catalog, prefix, base_extra, truth, out):
    """Match original files exactly and preserve both original full results."""
    result = dict(base_case=dict(case), exact_first_two_ccds=True,
        prefix_hashes={key: _array_hash(v) for key, v in prefix.items()},
        prefix_mean_hash=_array_hash(base_extra['mean']),
        prefix_components_hash=_array_hash(base_extra['components']),
        catalog_sha256=_json_hash(catalog), original_results=[])
    if case['kind'] == 'null':
        result['comparison_kind'] = 'fresh null; no historical paired fit'
        return result
    for version in ('campaign_v1', 'campaign_v2'):
        base = WORK/version
        data_path = base/(case['identity']+'_data.npz')
        result_path = base/(case['identity']+'_result.json.gz')
        with np.load(data_path, allow_pickle=False) as original:
            for name in DATA_KEYS:
                np.testing.assert_array_equal(prefix[name], original[name])
            for name, value in [('true_mean', base_extra['mean']),
                                ('true_components', base_extra['components']),
                                ('true_al_positions', base_extra['positions_al']),
                                ('true_sky_x', truth['sky_orbit_x']),
                                ('true_sky_y', truth['sky_orbit_y'])]:
                np.testing.assert_array_equal(value, original[name])
        with gzip.open(result_path, 'rt') as stream:
            old = json.load(stream)
        if old['case'] != case or _json_hash(old['catalog']) != _json_hash(catalog):
            raise ValueError('original case identity or independent catalog changed')
        if old['input_hashes'] != {key: _array_hash(prefix[key]) for key in old['input_hashes']}:
            raise ValueError('original recorded input hashes disagree')
        preserved = out/'paired_originals'/f'{version}_{case["identity"]}_result.json.gz'
        preserved.parent.mkdir(exist_ok=True)
        if preserved.exists() and _sha(preserved) != _sha(result_path):
            raise ValueError('preserved original result changed')
        if not preserved.exists():
            shutil.copyfile(result_path, preserved)
        search = old['search']
        result['original_results'].append(dict(version=version,
            source_path=str(result_path), data_path=str(data_path),
            source_sha256=_sha(result_path), data_sha256=_sha(data_path),
            preserved_path=str(preserved), case=old['case'],
            search_status=search['status'], chosen_host=search['chosen_host'],
            gap=search['gap'], ranking=search['ranking'],
            settings=json.loads((base/'design.json').read_text())['settings']))
    result['comparison_kind'] = 'exact original two-CCD prefix plus six independent CCDs'
    return result


def _save_gzip(path, row):
    temporary = path.with_name(path.name+'.partial')
    with gzip.open(temporary, 'wt') as stream:
        json.dump(validation.jsonable(row), stream, allow_nan=False)
    temporary.replace(path)


def prepare(case, out):
    cf = gm.read_in_C_functions()
    data, cat, truth, extra, prefix, base_extra = augment(case, cf)
    paired = verify_originals(case, cat, prefix, base_extra, truth, out)
    path = out/(case['identity']+'_data.npz')
    np.savez_compressed(path, **{k: data[k] for k in DATA_KEYS},
        true_mean=extra['mean'], true_components=extra['components'],
        true_al_positions=extra['positions_al'], true_sky_x=truth['sky_orbit_x'],
        true_sky_y=truth['sky_orbit_y'])
    row = dict(case=case, experiment_type='SIMULATION', status='prepared',
        truth=truth, catalog=cat, paired=paired,
        input_hashes={key: _array_hash(data[key]) for key in DATA_KEYS},
        input_file=str(path), input_file_sha256=_sha(path),
        augmentation=dict(n_ccd_original=2, n_ccd_total=8, extra_ccds=6,
            pointing_seed=[case['seed'], 104], photon_read_noise_seed=[case['seed'], 105],
            settings=SETTINGS), sources=fingerprints())
    return row


def worker(out, identity):
    """Owned subprocess: only the blind fit; parent enforces resource bounds."""
    from gaiamock3plus.sample_fit.multi_source import search_hosts
    path = out/(identity+'_result.json.gz')
    with gzip.open(path, 'rt') as stream:
        row = json.load(stream)
    started = time.monotonic()
    try:
        with np.load(row['input_file'], allow_pickle=False) as raw:
            data = {k: raw[k].copy() for k in DATA_KEYS}
        catalog = row['catalog']
        for name in ('nu', 'mean', 'covariance'):
            catalog[name] = np.asarray(catalog[name])
        data.update(background=20., window='1d', n_samples=data['counts'].shape[-1],
            n_neighbors=len(catalog['source_ids'])-1, nu=catalog['nu'],
            lsf_model=gs.lsf_model('gaia_edr3', n_modes=0),
            response_scope='idealized 1D AL sum; no AC loss, window reassignment or gating')
        if row['sources'] != fingerprints():
            raise ValueError('source fingerprints changed after preparation')
        for key in DATA_KEYS:
            if _array_hash(data[key]) != row['input_hashes'][key]:
                raise ValueError('prepared input hash mismatch for '+key)
        row['search'] = search_hosts(data, gm.read_in_C_functions(), catalog,
            seed=row['case']['seed']+10000, **SETTINGS)
        row['status'] = 'completed'
    except Exception as exc:
        row.update(status='exception', error=repr(exc), traceback=traceback.format_exc())
    row['elapsed_seconds'] = time.monotonic()-started
    _save_gzip(path, row)


def _monitored_worker(out, case, seconds, rss_mib):
    path = out/(case['identity']+'_result.json.gz')
    row = prepare(case, out)
    _save_gzip(path, row)
    command = [sys.executable, '-m', 'sample_fit.multi_source_ccd_validation',
               '--out', str(out), '--worker', case['identity']]
    started = time.monotonic()
    child = subprocess.Popen(command, cwd=ROOT)
    process = psutil.Process(child.pid)
    peak, reason = 0, None
    try:
        while child.poll() is None:
            try:
                rss = sum(p.memory_info().rss for p in [process]+process.children(recursive=True)
                          if p.is_running())
                peak = max(peak, rss)
            except psutil.NoSuchProcess:
                rss = 0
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
        raise
    code = child.wait()
    with gzip.open(path, 'rt') as stream:
        row = json.load(stream)
    if reason is not None or row['status'] == 'prepared':
        row.update(status='resource_stopped' if reason else 'worker_failed',
                   error=reason or f'owned worker exited {code} before saving a result')
    row['worker_resources'] = dict(command=command, worker_pid=child.pid,
        elapsed_seconds=time.monotonic()-started, peak_family_rss_bytes=peak,
        exit_code=code, stop_reason=reason, time_limit_seconds=seconds,
        rss_limit_mib=rss_mib)
    _save_gzip(path, row)
    return row


def run(out, limit=1, seconds=120., rss_mib=1024.):
    out.mkdir(parents=True, exist_ok=True)
    config = validation.jsonable(dict(version=VERSION, cases=design(), settings=SETTINGS,
        sources=fingerprints(), scan_input=str(validation.SCAN_INPUT),
        scan_sha256=_sha(validation.SCAN_INPUT), python=sys.version,
        platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
        time_limit_seconds=seconds, rss_limit_mib=rss_mib,
        comparison='append six independent CCDs to exact original two-CCD windows',
        scope='SIMULATION; four selected scenes; fixed true LSF and calibration; constant flux; no AC loss; no population claims'))
    manifest = out/'design.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError('changed sources/design; use a new versioned output directory')
    manifest.write_text(json.dumps(config, indent=2)+'\n')
    frozen = out/'frozen_sources'
    frozen.mkdir(exist_ok=True)
    for name in config['sources']:
        if not name.endswith('.py'):
            continue
        target = frozen/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and _sha(target) != config['sources'][name]:
            raise ValueError('frozen source changed')
        if not target.exists():
            shutil.copyfile(ROOT/name, target)
    ledger = out/'results.jsonl'
    previous = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    done = {row['case']['identity'] for row in previous}
    new = 0
    for case in design():
        if case['identity'] in done:
            continue
        if limit is not None and new >= limit:
            break
        started = time.monotonic()
        try:
            row = _monitored_worker(out, case, seconds, rss_mib)
        except Exception as exc:
            row = dict(case=case, experiment_type='SIMULATION', status='exception',
                       error=repr(exc), traceback=traceback.format_exc())
            _save_gzip(out/(case['identity']+'_result.json.gz'), row)
        row['total_elapsed_seconds'] = time.monotonic()-started
        _save_gzip(out/(case['identity']+'_result.json.gz'), row)
        compact = {k: v for k, v in row.items() if k != 'search'}
        search = row.get('search', {})
        compact.update(search_status=search.get('status'), chosen_host=search.get('chosen_host'))
        with ledger.open('a') as stream:
            stream.write(json.dumps(validation.jsonable(compact), allow_nan=False)+'\n')
        print(case['identity'], row['status'], search.get('status'), search.get('chosen_host'),
              round(row['total_elapsed_seconds'], 2), flush=True)
        new += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1)
    parser.add_argument('--worker')
    parser.add_argument('--time-limit-seconds', type=float, default=120.)
    parser.add_argument('--rss-limit-mib', type=float, default=1024.)
    args = parser.parse_args()
    if args.worker:
        worker(args.out.resolve(), args.worker)
    else:
        if args.limit < 1 or not 0 < args.time_limit_seconds <= 120 or not 0 < args.rss_limit_mib <= 1024:
            raise ValueError('positive limits required; at most 120 s and 1024 MiB per owned worker')
        run(args.out.resolve(), args.limit, args.time_limit_seconds, args.rss_limit_mib)
