"""Sample fit on the real DR4 pre-release geometry.  INJECTION: real scan times, scan angles and parallax factors of the pre-release sources
with an orbit, and their gaiamock-fitted astrometry and orbit as the truth; the CCD window samples are SIMULATED (the pre-release has no
window samples) with an injected comoving neighbor. Both routes fit the same samples. ASSUMED: 1D windows of 18 samples for every G (real
G < 13 windows are 2D; the 2D version with search_samples is windows_2d_test.py prerelease), the module's LSF, counts matched to
gaiamock's per-CCD error.
    python sample_fit/prerelease_injection.py OUT_PREFIX      ->  OUT_PREFIX.jsonl, OUT_PREFIX_orbits.png, OUT_PREFIX_windows.png
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus import gaiamock_samples as gs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PRERELEASE = os.environ.get('GAIA_DR4_PRERELEASE', 'data/'
                                                   'GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')
SOURCES = {1457486023639239296: 'source 1457...296 (G = 11.9)', 3937211745905473024: 'HD 114762 (G = 7.2)', 4318465066420528000: 'Gaia BH3 (G = 11.2)'}
NEIGHBORS = [(100.0, 0.3), (300.0, 0.5)]           # separation (mas), flux ratio
C_TRUE, C_CEN, C_SAM = '#C0392B', '0.45', '#1B6F7A'


def truth_from_prerelease(sid, cf):
    d = gt.epoch_astrometry_from_dr4(gt.prerelease_fetcher(PRERELEASE)(sid))
    t, psi, pf, y, e = (d[k] for k in ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err'))
    r = gm.fit_full_astrometric_cascade(t, psi, pf, y, e, cf)
    P, phi, ecc = r[10], r[12], r[14]
    _, mu = gm.get_astrometric_chi2(t, psi, pf, y, e, P, phi, ecc, cf)
    astro = (mu[0], mu[2], mu[4], mu[1], mu[3])                   # ra, dec, plx, pmra, pmdec
    A, B, F, G = mu[7], mu[5], mu[8], mu[6]
    return dict(t=t, psi=psi, pf=pf, g_mag=float(d['g_mag']), astro=astro, P=P, phi=phi, ecc=ecc, A=A, B=B, F=F, G=G,
                a0=float(gm.get_Campbell_elements(A, B, F, G)[0]))


def orbit_xy(P, phi, ecc, A, B, F, G, cf, n=600):
    tt = np.linspace(0, P / 365.25, n)
    X, Y = gt._orbit_basis(tt, P, phi, ecc, cf)
    return B * X + G * Y, A * X + F * Y


def main(prefix):
    cf = gm.read_in_C_functions()
    rows, cases = [], []
    for sid, label in SOURCES.items():
        tr = truth_from_prerelease(sid, cf)
        X, Y = gt._orbit_basis(tr['t'], tr['P'], tr['phi'], tr['ecc'], cf)
        x1, y1 = tr['B'] * X + tr['G'] * Y, tr['A'] * X + tr['F'] * Y
        for k, (rho, f) in enumerate(NEIGHBORS):
            t0 = time.time()
            rng = np.random.default_rng(sid % 100000 + k)
            pa, vpa = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
            nb = dict(dra=rho * np.sin(pa), ddec=rho * np.cos(pa), flux_ratio=f, pmra_rel=2.0 * np.sin(vpa), pmdec_rel=2.0 * np.cos(vpa), dplx=0.0)
            d = gs.simulate_windows(tr['t'], tr['psi'], tr['pf'], tr['astro'], (x1, y1), nb, tr['g_mag'], rng)
            prior = dict(dra=(nb['dra'] + 5 * rng.normal(), 5.0), ddec=(nb['ddec'] + 5 * rng.normal(), 5.0), flux_ratio=(f * (1 + 0.2 * rng.normal()), 0.2 * f))
            t, psi, pf, obs, err = gs.window_centroids(d)
            cfit, key, _ = gt.fit_tertiary_cascade(t, psi, pf, obs, err, cf, prior, window=18, binned=False)
            sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
            sfit = gs.fit_samples(d, gs.start_from_centroid_fit(cfit, d), cf, prior=sp)
            row = dict(source_id=sid, label=label, rho=rho, f=f, truth=dict(P=tr['P'], ecc=tr['ecc'], a0=tr['a0']),
                       centroid=dict(model=key, P=float(cfit['theta'][5]), ecc=float(cfit['theta'][6]), a0=float(cfit['a0_mas']), sa0=float(cfit['sigma_a0_mas']),
                                     f=float(cfit['tertiary']['values']['flux_ratio'])),
                       samples=dict(P=float(sfit['p'][5]), ecc=float(sfit['p'][7]), a0=sfit['a0_mas'], sa0=sfit['sigma_a0_mas'], f=sfit['flux_ratio'],
                                    sf=sfit['sigma_flux_ratio'], chi2_red=sfit['chi2'] / sfit['n']), seconds=time.time() - t0)
            rows.append(row)
            print('%-28s rho %3.0f f %.1f | true P %.1f a0 %.3f | centroid P %.1f a0 %.3f+-%.3f f %.3f | samples P %.1f a0 %.3f+-%.3f f %.3f+-%.3f chi2r %.3f  %.0fs'
                  % (label, rho, f, tr['P'], tr['a0'], row['centroid']['P'], row['centroid']['a0'], row['centroid']['sa0'], row['centroid']['f'],
                     row['samples']['P'], row['samples']['a0'], row['samples']['sa0'], row['samples']['f'], row['samples']['sf'], row['samples']['chi2_red'],
                     row['seconds']), flush=True)
            cases.append((tr, cfit, sfit, d, label, rho, f))
    with open(prefix + '.jsonl', 'w') as fh:
        fh.write('\n'.join(json.dumps(r) for r in rows) + '\n')

    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 12, 'axes.labelsize': 14, 'xtick.direction': 'in',
                         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
    # photocenter orbits on the sky: truth, centroid route, sample fit
    fig, axes = plt.subplots(len(NEIGHBORS), len(SOURCES), figsize=(15, 12), layout='constrained')
    for (tr, cfit, sfit, d, label, rho, f), ax in zip(cases, axes.T.ravel()):
        ax.plot(*orbit_xy(tr['P'], tr['phi'], tr['ecc'], tr['A'], tr['B'], tr['F'], tr['G'], cf), color=C_TRUE, lw=3, alpha=0.5, label='truth')
        th = cfit['theta']
        ax.plot(*orbit_xy(th[5], th[7], th[6], *th[8:12], cf), color=C_CEN, lw=1.3, ls='--',
                label='centroid route: $a_0$ = %.3f $\\pm$ %.3f' % (cfit['a0_mas'], cfit['sigma_a0_mas']))
        p = sfit['p']
        ax.plot(*orbit_xy(p[5], p[6], p[7], *p[8:12], cf), color=C_SAM, lw=1.5,
                label='sample fit: $a_0$ = %.3f $\\pm$ %.3f' % (sfit['a0_mas'], sfit['sigma_a0_mas']))
        ax.set_aspect('equal', adjustable='datalim')
        ax.invert_xaxis()
        ax.set_title('%s\nneighbor %.0f mas, $f$ = %.1f; true $a_0$ = %.3f mas' % (label, rho, f, tr['a0']), fontsize=12)
        ax.set_xlabel(r'$\Delta\alpha\cos\delta$ [mas]')
        ax.set_ylabel(r'$\Delta\delta$ [mas]')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), fontsize=10)
    fig.savefig(prefix + '_orbits.png', dpi=180)

    # data against model: one window per case (the transit with the neighbor closest to the binary along the scan)
    fig, axes = plt.subplots(len(NEIGHBORS), len(SOURCES), figsize=(15, 8.5), layout='constrained')
    for (tr, cfit, sfit, d, label, rho, f), ax in zip(cases, axes.T.ravel()):
        p = sfit['p']
        X, Y = gt._orbit_basis(d['t'], p[5], p[6], p[7], cf)
        u_b, u_n = gs._positions(d['t'], d['psi'], d['plx_factor'], p[:5], p[9] * X + p[11] * Y, p[8] * X + p[10] * Y,
                                 dict(dra=p[12], ddec=p[13], pmra_rel=p[14], pmdec_rel=p[15]))
        k = int(np.argmin(np.abs(np.abs(u_n - u_b) - 60.0)))
        model = gs.model_counts(p, d, cf)[k, 0]
        x = d['x'][k, 0] - u_b[k]
        ax.errorbar(x, d['counts'][k, 0], d['sigma'][k, 0], fmt='o', color='k', ms=4, lw=.8, label='data')
        ax.step(x, model, where='mid', color=C_SAM, lw=2, label='best-fit model')
        ax.step(x, 10 ** p[17] * 10 ** p[16] * gs.pixel_profile(d['x'][k, 0], u_n[k]) + p[18], where='mid', color='#E87D20', lw=1.2, ls='--', label='neighbor part')
        ax.set_xlim(-330, 330)
        ax.set_title('%s; all samples $\\chi^2/n$ = %.3f\nneighbor %.0f mas; in this window at %+.0f mas' % (label, sfit['chi2'] / sfit['n'], rho, u_n[k] - u_b[k]), fontsize=11)
        ax.set_xlabel('along scan from the binary [mas]')
        ax.set_ylabel('counts per sample')
        ax.legend(loc='upper left', fontsize=9.5)
    fig.savefig(prefix + '_windows.png', dpi=180)


if __name__ == '__main__':
    main(sys.argv[1])
