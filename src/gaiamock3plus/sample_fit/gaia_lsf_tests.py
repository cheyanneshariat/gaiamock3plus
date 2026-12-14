"""Sample fit when the TRUE LSF is Gaia's digitized EDR3 LSF (Rowell et al. 2021 Fig. 11; per FOV and colour).  SIMULATION ONLY.
Systems as one_system.make_system (G = 15 binary, P = 400 d, e = 0.3, a0 = 1.5 mas, parallax 5 mas; one comoving neighbor), with
colours nu_eff = 1.48 (binary) and 1.36 (neighbor), the FOV of each transit from fov_from_times, and the neighbor prior of
search_batch.py (position +-5 mas, flux ratio +-20 %, with random errors of that size). Every fit is search_samples (own period search).
The fitter's LSF is one of CONFIGS (d['lsf_model'] and fit_lsf_shape; the true colours are given to the fitter in every case).
    python sample_fit/gaia_lsf_tests.py grid OUT.jsonl CONFIG[,CONFIG...] [N]       neighbor at RHO x FLUX, N seeds each (default 4)
    python sample_fit/gaia_lsf_tests.py nullorbit OUT.jsonl CONFIG[,...] [N]         a0 = 0, neighbor f = 0.3 at RHO, N seeds each (6)
    python sample_fit/gaia_lsf_tests.py nullnb OUT.jsonl CONFIG[,...] [N]            no neighbor (f = 0): find_neighbor only, N systems (20)
    python sample_fit/gaia_lsf_tests.py summary OUT.jsonl [...]
    python sample_fit/gaia_lsf_tests.py crb                                          per-CCD photon-noise errors: Gaia LSF truth vs gaiamock
All runs are resumable (one row per system and config).
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RHO = (50.0, 100.0, 200.0, 400.0)
FLUX = (0.1, 0.5)
COLOURS = (1.48, 1.36)
TRUTH = dict(gaia_edr3=True)
BASIS_SETS = dict(full=dict(), colhold=dict(nus=(1.24, 1.60, 1.72)), fovhold=dict(fovs=(1,)))   # gaia_like_basis training sets
_BASES = {}


def basis(name):
    import one_system as os1
    if name not in _BASES:
        _BASES[name] = os1.gs.gaia_like_basis(**BASIS_SETS[name])
    return _BASES[name]


def configure(d, name):
    """set d['lsf_model'] for the fit configuration name; returns fit_lsf_shape. Names:
    true            Gaia's EDR3 LSF per FOV (the truth; control)
    nominal         the module's colour LSF, nothing fitted (the fitter's default)
    modes4          colour LSF + 4 modes + one LSF origin (fit_lsf_shape=True, the existing option)
    shift_fov       colour LSF + an LSF origin per FOV, no modes
    modes4_fovshift colour LSF + 4 modes (shared) + an origin per FOV
    modes4_fov      colour LSF + 4 modes per FOV + an origin per FOV
    gaiaH           Gaia's H0 + H1-H3 (Rowell Fig. 2) + one origin;  gaiaH_fov: coefficients and origin per FOV
    pcaK_SET_fov    gaia_like_basis(BASIS_SETS[SET]) with K modes, coefficients and origin per FOV (SET: full, colhold, fovhold)
    """
    import one_system as os1
    gs = os1.gs
    d['nu'] = COLOURS
    fixed = dict(true=(gs.lsf_model('gaia_edr3'), False), nominal=(None, False), modes4=(None, True),
                 shift_fov=(gs.lsf_model('colour', 0, fov_shift=True), True),
                 modes4_fovshift=(gs.lsf_model('colour', 4, fov_shift=True), True),
                 modes4_fov=(gs.lsf_model('colour', 4, fov_shift=True, fov_shape=True), True),
                 gaiaH=(gs.lsf_model('gaia_h', 3), True), gaiaH_fov=(gs.lsf_model('gaia_h', 3, fov_shift=True, fov_shape=True), True))
    if name in fixed:
        d['lsf_model'], shape = fixed[name]
        return shape
    if name.startswith('pca'):
        k, bset, _ = name[3:].split('_')
        d['lsf_model'] = gs.lsf_model('table', int(k), fov_shift=True, fov_shape=True, basis=basis(bset))
        return True
    raise ValueError(name)


def _lsf_params(p):
    import one_system as os1
    N = os1.gs.NAMES
    out = {}
    for k in ('lsf_shift', 'lsf_shift2') + tuple('lsf_a%d' % (i + 1) for i in range(8)) + tuple('lsf_b%d' % (i + 1) for i in range(8)):
        if p[N.index(k)] != 0.0:
            out[k] = float(p[N.index(k)])
    return out


def _done(path):
    return {(r['seed'], r['config']) for r in map(json.loads, open(path))} if os.path.exists(path) else set()


def _write(path, row):
    with open(path, 'a') as fh:
        fh.write(json.dumps(row) + '\n')


def systems(kind, n):
    out = []
    if kind == 'grid':
        for i, rho in enumerate(RHO):
            for j, f in enumerate(FLUX):
                for k in range(n):
                    out.append(dict(rho=rho, f_true=f, a0_true=1.5, seed=80000 + 1000 * i + 100 * j + k))
    elif kind == 'nullorbit':
        for i, rho in enumerate(RHO):
            for k in range(n):
                out.append(dict(rho=rho, f_true=0.3, a0_true=0.0, seed=85000 + 100 * i + k))
    else:
        for k in range(n):
            out.append(dict(rho=100.0, f_true=0.0, a0_true=1.5, seed=88000 + k))
    return out


def run(kind, path, configs, n):
    import one_system as os1
    gm, gs = os1.gm, os1.gs
    cf = gm.read_in_C_functions()
    done = _done(path)
    for s in systems(kind, n):
        todo = [c for c in configs if (s['seed'], c) not in done]
        if not todo:
            continue
        d, nb, prior, truth = os1.make_system(s['rho'], s['f_true'], s['seed'], cf, a0=s['a0_true'], colours=COLOURS, lsf_truth=TRUTH)
        sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))} if s['f_true'] > 0 else None
        for c in todo:
            d.pop('lsf_model', None)
            shape = configure(d, c)
            t0 = time.time()
            row = dict(s, config=c, P_true=truth['period'], n_fov1=int(np.sum(d['fov'] == 1)), n_fov2=int(np.sum(d['fov'] == 2)))
            if kind == 'nullnb':
                ns = gs.find_neighbor(d, cf, snr_peak=0.0, fit_lsf_shape=shape)
                b = ns['best'] or {}
                row.update(detected=ns['detected'], max_map_snr=ns['max_map_snr'], best_dchi2=b.get('delta_chi2', 0.0), best_sep=float(np.hypot(b.get('dra', np.nan), b.get('ddec', np.nan))),
                           best_f=b.get('flux_ratio', np.nan), chi2_single_red=ns['chi2_single'] / d['counts'].size, lsf=_lsf_params(ns['p_single']),
                           best_coeffs=b.get('lsf_coeffs'))
                msg = 'det %d dchi2 %8.1f at %5.1f mas f %.3f chi2r(single) %.4f' % (row['detected'], row['best_dchi2'], row['best_sep'], row['best_f'], row['chi2_single_red'])
            else:
                best, info = gs.search_samples(d, cf, prior=sp, fit_lsf_shape=shape)
                p = best['p']
                row.update(P=float(p[5]), ecc=float(p[7]), a0=best['a0_mas'], sa0=best['sigma_a0_mas'], f=best['flux_ratio'], sf=best['sigma_flux_ratio'],
                           dra_err=float(p[12] - nb['dra']), ddec_err=float(p[13] - nb['ddec']), chi2_red=best['chi2'] / best['n'], n=best['n'],
                           chi2_red_noorbit=info['no_orbit']['chi2'] / info['no_orbit']['n'], delta_chi2=info['delta_chi2'], delta_bic=info['delta_bic'],
                           plx=float(p[2]), splx=float(best['errors'][2]), lsf=_lsf_params(p))
                msg = 'P %7.1f a0 %.3f+-%.3f f %.4f+-%.4f chi2r %.4f dBIC %8.1f' % (row['P'], row['a0'], row['sa0'], row['f'], row['sf'], row['chi2_red'], row['delta_bic'])
            row['seconds'] = time.time() - t0
            _write(path, row)
            print('%-9s rho %3.0f f %.1f seed %5d %-18s %s  %.0fs' % (kind, s['rho'], s['f_true'], s['seed'], c, msg, row['seconds']), flush=True)


def summary(paths):
    rows = [json.loads(line) for p in paths for line in open(p)]
    configs = list(dict.fromkeys(r['config'] for r in rows))
    orbit = [r for r in rows if 'P' in r and r['a0_true'] > 0]
    if orbit:
        print('ORBIT FITS (a0 = 1.5 mas; z = (a0 - 1.5) / sigma over fits with P within 5 %; flux error = f_fit / f - 1)')
        print('%-18s %4s %6s %14s %6s %8s %20s %9s %8s %8s %10s' % ('config', 'n', 'P ok', 'z mean, rms', '|z|>3', 'sa0 med', 'df/f mean, rms, max', 'med|df/f|', 'f z rms', 'chi2/n', 'chi2/n max'))
        for c in configs:
            q = [r for r in orbit if r['config'] == c]
            if not q:
                continue
            ok = [r for r in q if abs(r['P'] / r['P_true'] - 1) < 0.05]
            z = np.array([(r['a0'] - 1.5) / r['sa0'] for r in ok])
            fe = np.array([r['f'] / r['f_true'] - 1 for r in q])
            fz = np.array([(r['f'] - r['f_true']) / r['sf'] for r in q])
            cr = np.array([r['chi2_red'] for r in q])
            print('%-18s %4d %3d/%-3d %+6.2f, %5.2f %6d %8.4f %+6.3f, %5.3f, %5.3f %9.4f %8.2f %8.4f %10.4f' % (
                c, len(q), len(ok), len(q), z.mean() if len(z) else np.nan, np.sqrt(np.mean(z ** 2)) if len(z) else np.nan, np.sum(np.abs(z) > 3),
                np.median([r['sa0'] for r in q]), fe.mean(), np.sqrt(np.mean(fe ** 2)), np.abs(fe).max(), np.median(np.abs(fe)), np.sqrt(np.mean(fz ** 2)),
                np.median(cr), cr.max()))
        print('per separation (z mean / rms, mean df/f) for each config:')
        for c in configs:
            q = [r for r in orbit if r['config'] == c]
            if not q:
                continue
            parts = []
            for rho in RHO:
                for f in FLUX:
                    qq = [r for r in q if r['rho'] == rho and r['f_true'] == f and abs(r['P'] / r['P_true'] - 1) < 0.05]
                    if qq:
                        z = np.array([(r['a0'] - 1.5) / r['sa0'] for r in qq])
                        parts.append('%g/%g: %+.1f/%.1f %+.3f' % (rho, f, z.mean(), np.sqrt(np.mean(z ** 2)), np.mean([r['f'] / f - 1 for r in qq])))
            print('  %-18s %s' % (c, ' | '.join(parts)))
    null = [r for r in rows if 'P' in r and r['a0_true'] == 0]
    if null:
        print('NO ORBIT (a0 = 0): false orbits at delta BIC > 10 (and > 0)')
        for c in configs:
            q = [r for r in null if r['config'] == c]
            if q:
                v = np.array([r['delta_bic'] for r in q])
                print('%-18s n %3d: dBIC > 10: %2d, > 0: %2d; dBIC median %.1f max %.1f; chi2/n (no orbit) median %.4f; fitted a0 median %.3f'
                      % (c, len(q), np.sum(v > 10), np.sum(v > 0), np.median(v), v.max(), np.median([r['chi2_red_noorbit'] for r in q]), np.median([r['a0'] for r in q])))
    nn = [r for r in rows if 'detected' in r]
    if nn:
        print('NO NEIGHBOR (f = 0): false neighbors (find_neighbor delta chi2 >= 50)')
        for c in configs:
            q = [r for r in nn if r['config'] == c]
            if q:
                v = np.array([r['best_dchi2'] for r in q])
                det = [r for r in q if r['detected']]
                print('%-18s n %3d: detected %2d; best dchi2 median %.1f max %.1f; detected at %s mas, f %s; chi2/n single median %.4f' % (
                    c, len(q), len(det), np.median(v), v.max(), '%.0f-%.0f' % (min(r['best_sep'] for r in det), max(r['best_sep'] for r in det)) if det else '-',
                    '%.2f-%.2f' % (min(r['best_f'] for r in det), max(r['best_f'] for r in det)) if det else '-', np.median([r['chi2_single_red'] for r in q])))


def crb():
    """per-CCD photon-noise (Cramer-Rao) AL error of a single centred star at G = 15 (background 20 per sample, read noise) for the counts of
    counts_for_g, with the reference LSF (= gaiamock's per-CCD error by construction) and with Gaia's LSF; averaged over the sub-sample phase"""
    import one_system as os1
    gm, gs = os1.gm, os1.gs
    N = gs.counts_for_g(15.0, 20.0)
    target = float(gm.al_uncertainty_per_ccd_interp(15.0))
    x0 = (np.arange(gs.N_SAMPLES) - (gs.N_SAMPLES - 1) / 2) * gs.PIX
    h = 0.01

    def sig(prof):
        out = []
        for ph in np.linspace(-0.5, 0.5, 16, endpoint=False) * gs.PIX:
            x = x0 + ph
            P, dP = prof(x, 0.0), (prof(x, h) - prof(x, -h)) / (2 * h)
            out.append(1 / np.sqrt(np.sum((N * dP) ** 2 / (N * P + 20.0 + gs.READ_NOISE ** 2))))
        return np.mean(out)
    print('G = 15: counts per CCD %.0f; gaiamock per-CCD error %.4f mas' % (N, target))
    print('  reference LSF (counts calibration)   %.4f mas (ratio %.3f)' % (sig(lambda x, u: gs.pixel_profile(x, u)), sig(lambda x, u: gs.pixel_profile(x, u)) / target))
    for nu in COLOURS:
        print('  module colour LSF nu %.2f           %.4f mas (ratio %.3f)' % (nu, sig(lambda x, u: gs.colour_profile(x, u, nu)), sig(lambda x, u: gs.colour_profile(x, u, nu)) / target))
        for fov in (1, 2):
            s = sig(lambda x, u: gs.gaia_profile(x, u, nu, fov))
            print('  Gaia EDR3 LSF nu %.2f FOV%d           %.4f mas (ratio %.3f)' % (nu, fov, s, s / target))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('grid', 'nullorbit', 'nullnb'):
        n = int(sys.argv[4]) if len(sys.argv) > 4 else dict(grid=4, nullorbit=6, nullnb=20)[mode]
        run(mode, sys.argv[2], sys.argv[3].split(','), n)
    elif mode == 'summary':
        summary(sys.argv[2:])
    elif mode == 'crb':
        crb()
