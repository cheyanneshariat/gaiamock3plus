"""Neighbor search without a position prior (gaiamock_samples.find_neighbor and search_samples(prior=None)).  SIMULATION.
Systems as one_system.make_system (G = 15 binary, P = 400 d, e = 0.3, a0 = 1.5 mas, parallax 5 mas; one comoving neighbor moving 3 mas/yr;
assumed LSF, 1D windows). For every system: find_neighbor, then search_samples without a prior and, for comparison, with the prior of
search_batch.py (position +-5 mas, flux ratio +-20 %, with random errors of that size).
    python sample_fit/neighbor_search_test.py grid OUT.jsonl N [faint]    separations RHO x flux ratios FLUX (faint: FAINT), N seeds each (resumable)
    python sample_fit/neighbor_search_test.py grid OUT.jsonl N lsf=S      RHO_LSF x FLUX_LSF with the LSF width fitted everywhere; S = true / assumed
    python sample_fit/neighbor_search_test.py null OUT.jsonl N M [S [fitlsf]]   N systems without a neighbor: find_neighbor with every map peak refined
                                                                          (the null distribution of delta chi2); the first M also search_samples;
                                                                          S = true LSF width / the fitter's (default 1: LSF known);
                                                                          fitlsf: fit the LSF width in find_neighbor's single-star fit
    python sample_fit/neighbor_search_test.py summary GRID.jsonl [GRID2.jsonl ...] [--null NULL.jsonl]
    python sample_fit/neighbor_search_test.py map RHO F SEED OUT_PREFIX   figure: detection map of one system
    python sample_fit/neighbor_search_test.py recovery OUT_PREFIX GRID.jsonl [GRID2.jsonl ...] [--null NULL.jsonl]
                                                                          figure: recovery, delta chi2 and errors against separation
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RHO = (50.0, 100.0, 200.0, 400.0, 800.0)
FLUX = (0.05, 0.2, 0.5)
FAINT = (0.005, 0.01, 0.02)
RHO_LSF = (50.0, 100.0, 200.0)       # cells of the fitted-LSF-width runs
FLUX_LSF = (0.01, 0.05, 0.2)
FOUND_MAS = 20.0                       # "found": detected and the detected position within this distance of the truth


def _done(path, key='seed'):
    return {r[key] for r in map(json.loads, open(path))} if os.path.exists(path) else set()


def _fit_row(best, info, seconds):
    p = best['p']
    return dict(P=float(p[5]), a0=best['a0_mas'], sa0=best['sigma_a0_mas'], f=best['flux_ratio'], sf=best['sigma_flux_ratio'], dra=float(p[12]),
                ddec=float(p[13]), chi2_red=best['chi2'] / best['n'], delta_chi2_orbit=info['delta_chi2'], seconds=seconds)


def _cand_row(c):
    return None if c is None else {k: c[k] for k in ('dra', 'ddec', 'pmra_rel', 'pmdec_rel', 'flux_ratio', 'errors', 'delta_chi2', 'map_snr', 'map_dra', 'map_ddec')}


def one(rho, f, seed, cf, with_prior=True, ns_kw=None, lsf_scale=1.0, fit_lsf=False):
    import one_system as os1
    gs = os1.gs
    d, nb, prior, truth = os1.make_system(rho, f, seed, cf, lsf_scale=lsf_scale)
    t0 = time.time()
    ns_kw = dict(ns_kw or {}, fit_lsf=fit_lsf)
    ns = gs.find_neighbor(d, cf, **ns_kw)
    t_ns = time.time() - t0
    row = dict(seed=seed, rho=rho, f_true=f, dra_true=nb['dra'], ddec_true=nb['ddec'], P_true=truth['period'], a0_true=truth['a0'],
               detected=ns['detected'], ambiguous=ns['ambiguous'], max_map_snr=ns['max_map_snr'], n_cand=len(ns['candidates']),
               best=_cand_row(ns['best']), mirror=_cand_row(ns['mirror']), chi2_single_red=ns['chi2_single'] / d['counts'].size, seconds_find=t_ns,
               lsf_scale=lsf_scale, fit_lsf=fit_lsf, lsf_scale_fit=ns['lsf_scale_single'])
    if ns['best'] is not None:
        row['pos_err_find'] = float(np.hypot(ns['best']['dra'] - nb['dra'], ns['best']['ddec'] - nb['ddec']))
    t0 = time.time()
    best, info = gs.search_samples(d, cf, prior=None, neighbor_search=ns_kw, fit_lsf=fit_lsf)
    row['noprior'] = _fit_row(best, info, time.time() - t0)
    row['noprior']['n_starts'] = len(info['neighbor_starts'])
    if with_prior:
        sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
        t0 = time.time()
        best, info = gs.search_samples(d, cf, prior=sp, fit_lsf=fit_lsf)
        row['prior'] = _fit_row(best, info, time.time() - t0)
    return row


def grid(path, n, faint=False, lsf_scale=None):
    '''lsf_scale (not None): true LSF width / assumed, with the width fitted everywhere, on the cells RHO_LSF x FLUX_LSF'''
    import one_system as os1
    cf = os1.gm.read_in_C_functions()
    done = _done(path)
    rhos, fluxes = (RHO, FAINT if faint else FLUX) if lsf_scale is None else (RHO_LSF, FLUX_LSF)
    for i, rho in enumerate(rhos):
        for j, f in enumerate(fluxes):
            for k in range(n):
                seed = (70000 if lsf_scale is not None else 50000 + 10000 * faint) + 1000 * i + 100 * j + k + 1
                if seed in done:
                    continue
                row = one(rho, f, seed, cf, lsf_scale=1.0 if lsf_scale is None else lsf_scale, fit_lsf=lsf_scale is not None)
                with open(path, 'a') as fh:
                    fh.write(json.dumps(row) + '\n')
                b = row['best'] or {}
                print('rho %4.0f f %.3f seed %5d: det %d dpos %6.2f f %.4f dchi2 %9.0f | noprior P %6.1f a0 %.3f+-%.3f | prior P %6.1f a0 %.3f  %3.0f+%3.0f s'
                      % (rho, f, seed, row['detected'], row.get('pos_err_find', np.nan), b.get('flux_ratio', np.nan), b.get('delta_chi2', np.nan),
                         row['noprior']['P'], row['noprior']['a0'], row['noprior']['sa0'], row['prior']['P'], row['prior']['a0'],
                         row['seconds_find'], row['noprior']['seconds']), flush=True)


def null(path, n, m, lsf_scale=1.0, fit_lsf=False):
    import one_system as os1
    cf = os1.gm.read_in_C_functions()
    done = _done(path)
    for k in range(n):
        seed = 90000 + k
        if seed in done:
            continue
        # snr_peak = 0: refine the highest map peaks however weak, to see the delta chi2 that noise alone gives
        row = one(100.0, 0.0, seed, cf, with_prior=False, ns_kw=dict(snr_peak=0.0), lsf_scale=lsf_scale, fit_lsf=fit_lsf) if k < m else None
        if row is None:
            d, nb, prior, truth = os1.make_system(100.0, 0.0, seed, cf, lsf_scale=lsf_scale)
            t0 = time.time()
            ns = os1.gs.find_neighbor(d, cf, snr_peak=0.0, fit_lsf=fit_lsf)
            row = dict(seed=seed, rho=100.0, f_true=0.0, detected=ns['detected'], max_map_snr=ns['max_map_snr'], best=_cand_row(ns['best']),
                       seconds_find=time.time() - t0)
        row['lsf_scale'], row['fit_lsf'] = lsf_scale, fit_lsf
        with open(path, 'a') as fh:
            fh.write(json.dumps(row) + '\n')
        bc = row['best'] or {}
        print('null seed %d: max map S/N %.2f, best dchi2 %.1f at %.0f mas (f %.4f), detected %d%s' % (seed, row['max_map_snr'], bc.get('delta_chi2', np.nan),
              np.hypot(bc.get('dra', np.nan), bc.get('ddec', np.nan)), bc.get('flux_ratio', np.nan), row['detected'], '' if 'noprior' not in row else ', search P %.1f a0 %.3f+-%.3f' % (row['noprior']['P'], row['noprior']['a0'], row['noprior']['sa0'])),
              flush=True)


def _z(r):
    return (r['a0'] - 1.5) / r['sa0']


def summary(paths, null_path=None):
    rows = [json.loads(line) for p in paths for line in open(p)]
    if rows:
        print('%5s %6s %4s | %6s %8s %8s %8s | %s | %s' % ('rho', 'f', 'n', 'found', 'dpos', 'df/f', 'dpos_fit', 'no prior: P ok, z mean/rms, max|z|', 'prior: P ok, z mean/rms, max|z|'))
        for rho in sorted({r['rho'] for r in rows}):
            for f in sorted({r['f_true'] for r in rows}):
                c = [r for r in rows if r['rho'] == rho and r['f_true'] == f]
                if not c:
                    continue
                found = [r for r in c if r['detected'] and r.get('pos_err_find', np.inf) < FOUND_MAS]
                dpos = np.median([r['pos_err_find'] for r in found]) if found else np.nan
                dfr = np.median([abs(r['best']['flux_ratio'] / f - 1) for r in found]) if found else np.nan
                dfit = np.median([np.hypot(r['noprior']['dra'] - r['dra_true'], r['noprior']['ddec'] - r['ddec_true']) for r in found]) if found else np.nan
                out = []
                for key in ('noprior', 'prior'):
                    ok = [r[key] for r in c if abs(r[key]['P'] / r['P_true'] - 1) < 0.05]
                    z = np.array([_z(q) for q in ok])
                    out.append('%2d/%2d %+5.2f %4.2f %4.1f' % (len(ok), len(c), z.mean(), np.sqrt(np.mean(z ** 2)), np.abs(z).max()) if len(z) else '-')
                print('%5.0f %6.3f %4d | %2d/%2d %8.3f %8.4f %8.3f | %s | %s' % (rho, f, len(c), len(found), len(c), dpos, dfr, dfit, out[0], out[1]))
        for key in ('noprior', 'prior'):
            ok = [r[key] for r in rows if abs(r[key]['P'] / r['P_true'] - 1) < 0.05]
            z = np.array([_z(q) for q in ok])
            print('all %-8s P right %d/%d, a0 z mean %+.2f rms %.2f, |z|>3: %d, median time %.0f s' % (key, len(ok), len(rows), z.mean(), np.sqrt(np.mean(z ** 2)),
                  np.sum(np.abs(z) > 3), np.median([r[key]['seconds'] for r in rows])))
        print('median find_neighbor time %.1f s; ambiguous (mirror tried): %d/%d' % (np.median([r['seconds_find'] for r in rows]), sum(r['ambiguous'] for r in rows), len(rows)))
    if null_path:
        nr = [json.loads(line) for line in open(null_path)]
        dc = np.array([(r['best'] or {}).get('delta_chi2', 0.0) for r in nr])
        sn = np.array([r['max_map_snr'] for r in nr])
        print('NULL (%d systems, true LSF width / assumed %s, LSF width fitted %s): max map S/N median %.2f, max %.2f; best refined delta chi2 median %.1f, 90th pct %.1f, max %.1f; detected %d/%d'
              % (len(nr), nr[0].get('lsf_scale', 1.0), nr[0].get('fit_lsf', False), np.median(sn), sn.max(), np.median(dc), np.percentile(dc, 90), dc.max(), sum(r['detected'] for r in nr), len(nr)))
        full = [r for r in nr if 'noprior' in r]
        if full:
            z = np.array([_z(r['noprior']) for r in full])
            print('NULL search_samples(prior=None), %d systems: P right %d, neighbor fitted %d, a0 z mean %+.2f rms %.2f'
                  % (len(full), sum(abs(r['noprior']['P'] / 400 - 1) < 0.05 for r in full), sum(r['noprior']['f'] > 0 for r in full), z.mean(), np.sqrt(np.mean(z ** 2))))


# ------------------------------------------------------------------------------------------------------------------------------- figures
def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13, 'axes.labelsize': 15, 'xtick.direction': 'in',
                         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
    return plt


def map_figure(rho, f, seed, prefix):
    plt = _style()
    import one_system as os1
    gs = os1.gs
    cf = os1.gm.read_in_C_functions()
    d, nb, prior, truth = os1.make_system(rho, f, seed, cf)
    ns = gs.find_neighbor(d, cf, keep_map=True)
    m = ns['map']
    ext = [m['dra'][0], m['dra'][-1], m['ddec'][0], m['ddec'][-1]]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), layout='constrained')
    from matplotlib.colors import LogNorm
    for ax, half in zip(axes, (m['dra'][-1], min(2.5 * rho, m['dra'][-1] / 3))):
        im = ax.imshow(np.clip(m['snr'], 1.0, None), origin='lower', extent=ext, cmap='magma', norm=LogNorm(1.0, np.nanmax(m['snr'])),
                       interpolation='nearest')
        step = 1000.0 if half > 1200 else (200.0 if half > 300 else 100.0)
        ticks = np.arange(-np.floor(half / step) * step, half, step)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.plot(nb['dra'], nb['ddec'], 'o', ms=16, mfc='none', mec='#2BB5C4', mew=1.6, label='true neighbor')
        if ns['best'] is not None:
            ax.plot(ns['best']['dra'], ns['best']['ddec'], '+', ms=12, color='#2BB5C4', mew=1.4, label='fitted')
        ax.plot(0, 0, '*', ms=11, color='w', mec='k', mew=0.6, label='binary')
        ax.set_xlim(half, -half)                     # east to the left
        ax.set_ylim(-half, half)
        ax.set_xlabel(r'$\Delta\alpha^{*}$ (mas)')
        ax.set_aspect('equal')
    axes[0].set_ylabel(r'$\Delta\delta$ (mas)')
    axes[1].legend(loc='lower right', fontsize=11, labelcolor='w')
    fig.colorbar(im, ax=axes, shrink=0.9, label='detection S/N (clipped at 1)')
    b = ns['best']
    print('truth dra %.2f ddec %.2f f %.3f | found dra %.2f ddec %.2f f %.4f, dchi2 %.0f, map S/N %.0f' % (nb['dra'], nb['ddec'], f, b['dra'], b['ddec'],
          b['flux_ratio'], b['delta_chi2'], b['map_snr']))
    for ext_ in ('png', 'pdf'):
        fig.savefig('%s.%s' % (prefix, ext_), dpi=150)


def recovery_figure(prefix, paths, dchi2_min=50.0, null_max=None):
    plt = _style()
    rows = [json.loads(line) for p in paths for line in open(p)]
    fl = sorted({r['f_true'] for r in rows})
    rho = sorted({r['rho'] for r in rows})
    cmap = plt.get_cmap('viridis')
    cols = {f: cmap(0.9 * k / max(len(fl) - 1, 1)) for k, f in enumerate(fl)}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), layout='constrained', sharex=True)
    axes = axes.ravel()
    for k, f in enumerate(fl):
        frac, dch, dpos, dfr, lo, hi = [], [], [], [], [], []
        for r_ in rho:
            c = [r for r in rows if r['rho'] == r_ and r['f_true'] == f]
            found = [r for r in c if r['detected'] and r.get('pos_err_find', np.inf) < FOUND_MAS]
            frac.append(len(found) / len(c) if c else np.nan)
            dch.append(np.median([r['best']['delta_chi2'] for r in c if r['best']]) if c else np.nan)
            dp = [r['pos_err_find'] for r in found]
            dpos.append(np.median(dp) if dp else np.nan)
            lo.append(np.min(dp) if dp else np.nan)
            hi.append(np.max(dp) if dp else np.nan)
            dfr.append(np.median([abs(r['best']['flux_ratio'] / f - 1) for r in found]) if found else np.nan)
        x = np.array(rho) * (1 + 0.04 * (k - (len(fl) - 1) / 2))      # small horizontal offsets so the series do not overlap
        axes[0].plot(x, frac, 'o-', color=cols[f], label=r'$f = %g$' % f)
        axes[1].plot(x, dch, 'o-', color=cols[f])
        axes[2].errorbar(x, dpos, yerr=[np.array(dpos) - lo, np.array(hi) - dpos], fmt='o-', color=cols[f], capsize=2)
        axes[3].plot(x, dfr, 'o-', color=cols[f])
    axes[1].axhline(dchi2_min, color='0.3', ls='--', lw=1.2)
    axes[1].text(rho[-1] * 1.1, dchi2_min * 1.25, 'threshold', fontsize=11, color='0.3', va='bottom', ha='right')
    if null_max is not None:
        axes[1].axhline(null_max, color='0.3', ls=':', lw=1.2)
        axes[1].text(rho[-1] * 1.1, null_max / 1.25, 'largest without a neighbor', fontsize=11, color='0.3', va='top', ha='right')
    axes[1].set_ylim(3.0, 3 * max(r['best']['delta_chi2'] for r in rows if r['best']))
    axes[0].set_ylim(-0.05, 1.1)
    axes[0].set_ylabel('fraction found')
    axes[1].set_ylabel(r'detection $\Delta\chi^2$')
    axes[2].set_ylabel('position error (mas)')
    axes[3].set_ylabel(r'$|f_{\rm fit} / f - 1|$')
    for ax in axes[1:]:
        ax.set_yscale('log')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xticks(rho)
        ax.set_xticklabels(['%g' % r for r in rho])
        ax.xaxis.set_minor_locator(plt.NullLocator())
    for ax in axes[2:]:
        ax.set_xlabel('separation (mas)')
    axes[0].legend(loc='lower right', fontsize=11, ncol=2)
    for ext_ in ('png', 'pdf'):
        fig.savefig('%s.%s' % (prefix, ext_), dpi=150)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'grid':
        lsf = [a for a in sys.argv[4:] if a.startswith('lsf=')]
        grid(sys.argv[2], int(sys.argv[3]), faint='faint' in sys.argv[4:], lsf_scale=float(lsf[0][4:]) if lsf else None)
    elif mode == 'null':
        null(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else 1.0, 'fitlsf' in sys.argv[6:])
    elif mode == 'summary':
        args = sys.argv[2:]
        np_ = args[args.index('--null') + 1] if '--null' in args else None
        summary([a for a in args if a not in ('--null', np_)], np_)
    elif mode == 'map':
        map_figure(float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif mode == 'recovery':
        args = sys.argv[3:]
        nm = [json.loads(line) for line in open(args[args.index('--null') + 1])] if '--null' in args else None
        recovery_figure(sys.argv[2], [a for a in args if a.endswith('.jsonl') and (nm is None or a != args[args.index('--null') + 1])],
                        null_max=max((r['best'] or {}).get('delta_chi2', 0.0) for r in nm) if nm else None)
