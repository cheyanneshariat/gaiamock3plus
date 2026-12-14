"""2D windows (G < 13) in the sample fit: validation.  SIMULATION and INJECTION.
  acsign              the AC sign convention against the DR4 pre-release parallax_factor_ac (real data; no fit)
  run OUT.jsonl N     grid: G = 11 and 12.5 binaries (P = 400 d, e = 0.3, a0 = 1.5 mas, parallax 5 mas) with a comoving neighbor at 100,
                      300, 600, 1000 mas and flux ratio 0.2, 0.5, N seeds per cell; 2D mock windows; chi2/n at the true parameters and
                      the sample fit's own period search (search_samples) with priors +-5 mas, +-20 % flux.  Resumable.
  prerelease OUT.jsonl  the 6 cases of search_batch.py prerelease (real DR4 pre-release geometry of the 3 sources with an orbit, their
                      gaiamock-fitted astrometry and orbit as truth) with 2D windows and DR4's real parallax_factor_ac; the same neighbors
                      and priors as the 1D run, new window noise.
  summary OUT.jsonl [1D.jsonl]   tables; for prerelease output with the 1D search_samples results (search_batch.py prerelease) beside
    python sample_fit/windows_2d_test.py run "sample_fit/windows_2d/grid.jsonl" 4
"""
import os, sys, json, time, copy, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
G_GRID = (11.0, 12.5)
RHO = (100.0, 300.0, 600.0, 1000.0)
FLUX = (0.2, 0.5)


def truth_vector(d, nb, truth, cf):
    """true parameter vector (order gs.NAMES) of a make_system mock: Thiele-Innes constants by least squares on the true orbit (exact)"""
    import one_system as os1
    gt, gs = os1.gt, os1.gs
    o, P = truth['orbit'], truth['period']
    x1, y1 = gt.keplerian_relative_orbit(d['t'], P, o['Tp'], o['ecc'], o['omega'], o['inc'], o['w'], truth['a0'], cf)
    phi_p = 2 * np.pi * o['Tp'] / P                                      # gaiamock: mean anomaly = 2 pi t / P - phi_p
    X, Y = gt._orbit_basis(d['t'], P, phi_p, o['ecc'], cf)
    c = np.linalg.lstsq(np.c_[X, Y], np.c_[x1, y1], rcond=None)[0]       # x1 = B X + G Y, y1 = A X + F Y
    v = dict(ra=0.0, dec=0.0, plx=truth['plx'], pmra=3.0, pmdec=-4.0, P=P, phi_p=phi_p, ecc=o['ecc'], A=c[0, 1], B=c[0, 0], F=c[1, 1], G=c[1, 0],
             dra=nb['dra'], ddec=nb['ddec'], pmra_rel=nb['pmra_rel'], pmdec_rel=nb['pmdec_rel'], log10_f=np.log10(nb['flux_ratio']),
             log10_N=np.log10(d['n_counts']), background=d['background'])
    return np.array([v.get(k, 0.0) for k in gs.NAMES])


def objective_at(p, d, prior, cf):
    """(data chi2, prior chi2) of the parameter vector p, as fit_samples minimizes them"""
    import one_system as os1
    gs = os1.gs
    chi2 = float(np.sum(((d['counts'] - gs.model_counts(p, d, cf)) / d['sigma']) ** 2))
    return chi2, float(sum(((p[gs.NAMES.index(k)] - m) / s) ** 2 for k, (m, s) in prior.items()))


def _prior(prior):
    return {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}


def _row(best, info, seconds, nb, **extra):
    p, e = best['p'], best['errors']
    return dict(P=float(p[5]), ecc=float(p[7]), a0=best['a0_mas'], sa0=best['sigma_a0_mas'], f=best['flux_ratio'], sf=best['sigma_flux_ratio'],
                dra=float(p[12]), ddec=float(p[13]), sdra=float(e[12]), sddec=float(e[13]), dra_true=float(nb['dra']), ddec_true=float(nb['ddec']),
                chi2_red=best['chi2'] / best['n'], n=int(best['n']), delta_chi2=info['delta_chi2'], delta_bic=info['delta_bic'],
                n_candidates=len(info['candidates']), seconds=seconds, **extra)


def run(path, n):
    import one_system as os1
    gm, gs = os1.gm, os1.gs
    cf = gm.read_in_C_functions()
    done = {(r['g'], r['seed']) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    for ig, g in enumerate(G_GRID):
        for i, rho in enumerate(RHO):
            for j, f in enumerate(FLUX):
                for k in range(n):
                    seed = 10000 * (ig + 1) + 1000 * i + 100 * j + k + 1
                    if (g, seed) in done:
                        continue
                    t0 = time.time()
                    d, nb, prior, truth = os1.make_system(rho, f, seed, cf, g_mag=g, window='2d')
                    c2, c2p = objective_at(truth_vector(d, nb, truth, cf), d, _prior(prior), cf)
                    best, info = gs.search_samples(d, cf, prior=_prior(prior))
                    row = _row(best, info, time.time() - t0, nb, g=g, seed=seed, rho=rho, f_true=f, P_true=truth['period'], a0_true=truth['a0'],
                               chi2_red_truth=c2 / d['counts'].size, dchi2_truth_best=c2 + c2p - best['chi2'] - best['chi2_prior'], n_transits=len(d['t']))
                    with open(path, 'a') as fh:
                        fh.write(json.dumps(row) + '\n')
                    print('G %4.1f rho %5.0f f %.1f seed %5d: chi2r(truth) %.4f | P %7.1f a0 %.4f+-%.4f (z %+.2f) f %.4f+-%.4f chi2r %.4f, chi2 truth - best %.1f  %.0fs'
                          % (g, rho, f, seed, row['chi2_red_truth'], row['P'], row['a0'], row['sa0'], (row['a0'] - 1.5) / row['sa0'], row['f'], row['sf'],
                             row['chi2_red'], row['dchi2_truth_best'], row['seconds']), flush=True)


def prerelease_pf_ac(rows, tr_t):
    """DR4's parallax_factor_ac for the transits kept by gt.epoch_astrometry_from_dr4 (default settings, as truth_from_prerelease)"""
    import prerelease_injection as pi
    ea = pi.gt.epoch_astrometry_from_dr4(rows)
    assert np.allclose(ea['t_ast_yr'], tr_t)
    pf_ac = dict(zip(np.asarray(rows['transit_id'], np.int64), np.asarray(rows['parallax_factor_ac'], float)))
    return np.array([pf_ac[tid] for tid in ea['transit_id']])


def prerelease(path):
    import prerelease_injection as pi
    gm, gt, gs = pi.gm, pi.gt, pi.gs
    cf = gm.read_in_C_functions()
    fetch = gt.prerelease_fetcher(pi.PRERELEASE)
    out = []
    for sid, label in pi.SOURCES.items():
        tr = pi.truth_from_prerelease(sid, cf)
        pf_ac = prerelease_pf_ac(fetch(sid), tr['t'])
        X, Y = gt._orbit_basis(tr['t'], tr['P'], tr['phi'], tr['ecc'], cf)
        x1, y1 = tr['B'] * X + tr['G'] * Y, tr['A'] * X + tr['F'] * Y
        window = '2d' if tr['g_mag'] < gs.G_2D else '1d'
        for k, (rho, f) in enumerate(pi.NEIGHBORS):
            t0 = time.time()
            rng = np.random.default_rng(sid % 100000 + k)              # the same neighbor draws as prerelease_injection.py / search_batch.py
            pa, vpa = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
            nb = dict(dra=rho * np.sin(pa), ddec=rho * np.cos(pa), flux_ratio=f, pmra_rel=2.0 * np.sin(vpa), pmdec_rel=2.0 * np.cos(vpa), dplx=0.0)
            rng1 = copy.deepcopy(rng)                                    # replay the 1D windows only to draw the same prior as the 1D run
            gs.simulate_windows(tr['t'], tr['psi'], tr['pf'], tr['astro'], (x1, y1), nb, tr['g_mag'], rng1)
            prior = dict(dra=(nb['dra'] + 5 * rng1.normal(), 5.0), ddec=(nb['ddec'] + 5 * rng1.normal(), 5.0), flux_ratio=(f * (1 + 0.2 * rng1.normal()), 0.2 * f))
            d = gs.simulate_windows(tr['t'], tr['psi'], tr['pf'], tr['astro'], (x1, y1), nb, tr['g_mag'], np.random.default_rng([sid % 100000 + k, 2]),
                                    window=window, pf_ac=pf_ac)
            best, info = gs.search_samples(d, cf, prior=_prior(prior))
            pt = dict(zip(('ra', 'dec', 'plx', 'pmra', 'pmdec'), tr['astro']), P=tr['P'], phi_p=tr['phi'], ecc=tr['ecc'], A=tr['A'], B=tr['B'], F=tr['F'],
                      G=tr['G'], dra=nb['dra'], ddec=nb['ddec'], pmra_rel=nb['pmra_rel'], pmdec_rel=nb['pmdec_rel'], log10_f=np.log10(f),
                      log10_N=np.log10(d['n_counts']), background=d['background'])
            c2, c2p = objective_at(np.array([pt.get(k, 0.0) for k in gs.NAMES]), d, _prior(prior), cf)
            row = _row(best, info, time.time() - t0, nb, source_id=sid, label=label, window=window, rho=rho, f_true=f, P_true=tr['P'], a0_true=tr['a0'],
                       g_mag=tr['g_mag'], pf_ac_mean=float(pf_ac.mean()), chi2_red_truth=c2 / d['counts'].size,
                       dchi2_truth_best=c2 + c2p - best['chi2'] - best['chi2_prior'])
            out.append(row)
            print('%-28s %s rho %3.0f: true P %.1f a0 %.3f | search P %.1f a0 %.3f+-%.3f (z %+.2f) f %.4f chi2r %.4f (truth %.4f, chi2 truth - best %.1f)  %.0fs'
                  % (label, window, rho, tr['P'], tr['a0'], row['P'], row['a0'], row['sa0'], (row['a0'] - tr['a0']) / row['sa0'], row['f'], row['chi2_red'],
                     row['chi2_red_truth'], row['dchi2_truth_best'], row['seconds']), flush=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(json.dumps(r) for r in out) + '\n')


def summary(path, ref_path=None):
    rows = [json.loads(line) for line in open(path)]
    z = lambda r: (r['a0'] - r['a0_true']) / r['sa0']
    ok = lambda r: abs(r['P'] / r['P_true'] - 1) < 0.05
    if 'source_id' in rows[0]:
        ref = {(r['source_id'], r['rho']): r for r in map(json.loads, open(ref_path))} if ref_path else {}
        print('%-28s %5s | %-56s | %-44s' % ('source', 'rho', '2D windows: P, a0 +- sigma (z), f, chi2/n, chi2 truth-best', '1D windows (search_batch.py prerelease)'))
        for r in rows:
            q = ref.get((r['source_id'], r['rho']))
            one = '%7.1f %.3f+-%.3f (%+.2f) %.4f %.3f %+8.1f' % (r['P'], r['a0'], r['sa0'], z(r), r['f'], r['chi2_red'], r['dchi2_truth_best'])
            two = '' if q is None else '%7.1f %.3f+-%.3f (%+.2f) %.4f %.3f' % (q['P'], q['a0'], q['sa0'], z(q), q['f'], q['chi2_red'])
            print('%-28s %5.0f | %-56s | %-44s' % (r['label'], r['rho'], one, two))
        for name, rr in (('2D', rows), ('1D', list(ref.values()))):
            if rr:
                zz = np.array([z(r) for r in rr if ok(r)])
                print('%s: P right %d/%d, a0 z rms %.2f, max |z| %.2f, median sigma(a0)/a0 %.3f' % (name, sum(map(ok, rr)), len(rr), np.sqrt(np.mean(zz ** 2)),
                      np.abs(zz).max(), np.median([r['sa0'] / r['a0_true'] for r in rr])))
        return
    print('%5s %6s %4s | %5s %13s %14s %14s %14s %14s %16s %8s' % ('G', 'rho', 'f', 'n', 'P right', 'a0 z mean', 'a0 z rms', 'sigma(a0)', 'chi2r truth',
                                                                 'f err (median)', 'pos z rms'))
    for g in G_GRID:
        for rho in RHO:
            for f in FLUX:
                c = [r for r in rows if r['g'] == g and r['rho'] == rho and r['f_true'] == f]
                if not c:
                    continue
                zz = np.array([z(r) for r in c if ok(r)])
                pos = np.concatenate([[(r['dra'] - r['dra_true']) / r['sdra'], (r['ddec'] - r['ddec_true']) / r['sddec']] for r in c])
                print('%5.1f %6.0f %4.1f | %5d %8d/%-4d %+14.2f %14.2f %14.4f %14.4f %15.2f%% %8.2f'
                      % (g, rho, f, len(c), sum(map(ok, c)), len(c), zz.mean(), np.sqrt(np.mean(zz ** 2)), np.median([r['sa0'] for r in c]),
                         np.median([r['chi2_red_truth'] for r in c]), 100 * np.median([abs(r['f'] / r['f_true'] - 1) for r in c]), np.sqrt(np.mean(pos ** 2))))
    zz = np.array([z(r) for r in rows if ok(r)])
    pos = np.concatenate([[(r['dra'] - r['dra_true']) / r['sdra'], (r['ddec'] - r['ddec_true']) / r['sddec']] for r in rows])
    ct = np.array([r['chi2_red_truth'] for r in rows])
    print('all %d: P right %d, a0 z mean %+.2f rms %.2f, |z| > 3: %d; neighbor position z rms %.2f; chi2/n at truth median %.4f (range %.4f-%.4f); '
          'chi2/n best median %.4f; median time %.0f s' % (len(rows), sum(map(ok, rows)), zz.mean(), np.sqrt(np.mean(zz ** 2)), np.sum(np.abs(zz) > 3),
                                                             np.sqrt(np.mean(pos ** 2)), np.median(ct), ct.min(), ct.max(),
                                                             np.median([r['chi2_red'] for r in rows]), np.median([r['seconds'] for r in rows])))
    print('chi2(truth) - chi2(best), data + prior: median %.1f, min %.1f (negative = the search missed a better solution)'
          % (np.median([r['dchi2_truth_best'] for r in rows]), min(r['dchi2_truth_best'] for r in rows)))
    for r in rows:
        if not ok(r) or abs(z(r)) > 3 or r['dchi2_truth_best'] < 0:
            print('   check: %s' % {k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in ('g', 'seed', 'rho', 'f_true', 'P', 'a0', 'sa0', 'f', 'chi2_red', 'chi2_red_truth', 'dchi2_truth_best')})


def acsign():
    """parallax factors from an Earth ephemeris, projected with the module's AC convention, against DR4's parallax_factor_ac"""
    import prerelease_injection as pi
    gt, gs = pi.gt, pi.gs
    from astropy.table import Table
    tab = Table.read(pi.PRERELEASE)
    rms = lambda v: float(np.sqrt(np.mean(v ** 2)))
    for sid in np.unique(tab['source_id']):
        r = tab[tab['source_id'] == sid]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)                  # transits without any CCD time or angle
            tt = np.nanmean(gt._stack(r['obs_time_tcb']), axis=1)
            th = np.radians(np.nanmean(gt._stack(r['scan_pos_angle']), axis=1))
        t = (gt._J2010_JD + (tt + np.asarray(r['obs_time_bary_corr'], float)) / gt._NS_PER_DAY - gt._DR4_REF_JD) / 365.25
        pal, pac = np.asarray(r['parallax_factor_al'], float), np.asarray(r['parallax_factor_ac'], float)
        ok = np.isfinite(t) & np.isfinite(th) & np.isfinite(pal) & np.isfinite(pac)
        ac = gs.parallax_factor_ac(t[ok], th[ok], float(r['ra0'][0]), float(r['dec0'][0]), pal[ok])
        print('%20d  %3d transits: DR4 parallax_factor_ac mean %+.3f (std %.4f); this convention: rms difference %.4f, opposite sign %.3f'
              % (sid, ok.sum(), pac[ok].mean(), pac[ok].std(), rms(ac - pac[ok]), rms(-ac - pac[ok])))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'run':
        run(sys.argv[2], int(sys.argv[3]))
    elif mode == 'prerelease':
        prerelease(sys.argv[2])
    elif mode == 'summary':
        summary(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif mode == 'acsign':
        acsign()
