"""One mock system: centroid route (gaiamock_tertiary on window centroids) against the sample fit.  SIMULATION.
    python sample_fit/one_system.py RHO F SEED [noprior]"""
import os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus import gaiamock_samples as gs


def make_system(rho, f, seed, c_funcs, g_mag=15.0, plx=5.0, period=400.0, a0=1.5, lsf_scale=1.0, colours=None, lsf_truth=None, window='1d'):
    '''window='2d': 2D windows, with the AC parallax factors of gaiamock's scans from gs.parallax_factor_ac'''
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    ra, dec = rng.uniform(0, 360), np.degrees(np.arcsin(rng.uniform(-1, 1)))
    orb = dict(period=period, Tp=rng.uniform(0, period), ecc=0.3, omega=rng.uniform(0, np.pi), inc=np.arccos(rng.uniform(-1, 1)), w=rng.uniform(0, 2 * np.pi))
    t, psi, pf, _, _ = gm.predict_astrometry_binary_in_terms_of_a0(ra, dec, plx, 3.0, -4.0, orb['period'], orb['Tp'], orb['ecc'], orb['omega'], orb['inc'],
                                                                   orb['w'], a0, g_mag, 'dr4', c_funcs)
    x1, y1 = gt.keplerian_relative_orbit(t, orb['period'], orb['Tp'], orb['ecc'], orb['omega'], orb['inc'], orb['w'], a0, c_funcs)
    pa, vpa = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    nb = dict(dra=rho * np.sin(pa), ddec=rho * np.cos(pa), flux_ratio=f, pmra_rel=3.0 * np.sin(vpa), pmdec_rel=3.0 * np.cos(vpa), dplx=0.0)
    pf_ac = gs.parallax_factor_ac(t, psi, ra, dec, pf) if window == '2d' else None
    d = gs.simulate_windows(t, psi, pf, (0.0, 0.0, plx, 3.0, -4.0), (x1, y1), nb, g_mag, rng, lsf_scale=lsf_scale, colours=colours, lsf_truth=lsf_truth,
                            window=window, pf_ac=pf_ac)
    prior = dict(dra=(nb['dra'] + 5 * rng.normal(), 5.0), ddec=(nb['ddec'] + 5 * rng.normal(), 5.0),
                 flux_ratio=(f * (1 + 0.2 * rng.normal()), 0.2 * f))
    return d, nb, prior, dict(a0=a0, period=period, plx=plx, orbit=orb, ra=ra, dec=dec)


if __name__ == '__main__':
    rho, f, seed = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    use_prior = 'noprior' not in sys.argv
    cf = gm.read_in_C_functions()
    d, nb, prior, truth = make_system(rho, f, seed, cf)
    t, psi, pf, obs, err = gs.window_centroids(d)
    print('counts per CCD %.0f; centroid error per transit: median %.4f mas (gaiamock per-CCD %.3f / sqrt(8) = %.4f)'
          % (d['n_counts'], np.median(err), gm.al_uncertainty_per_ccd_interp(15.0), gm.al_uncertainty_per_ccd_interp(15.0) / np.sqrt(8)))
    t0 = time.time()
    cfit, key, _ = gt.fit_tertiary_cascade(t, psi, pf, obs, err, cf, prior, window=18, binned=False)
    print('centroid route (%s): P %.1f a0 %.3f +- %.3f  f %.3f +- %.3f  (%.0f s)' % (key, cfit['theta'][5], cfit['a0_mas'], cfit['sigma_a0_mas'],
          cfit['tertiary']['values']['flux_ratio'], cfit['tertiary']['values'].get('flux_ratio_err', np.nan), time.time() - t0))
    sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))} if use_prior else None
    t0 = time.time()
    sfit = gs.fit_samples(d, gs.start_from_centroid_fit(cfit, d), cf, prior=sp)
    print('sample fit: P %.1f a0 %.3f +- %.3f  f %.3f +- %.3f  chi2/n %.3f  (%.0f s)' % (sfit['p'][5], sfit['a0_mas'], sfit['sigma_a0_mas'], sfit['flux_ratio'],
          sfit['sigma_flux_ratio'], sfit['chi2'] / sfit['n'], time.time() - t0))
    print('truth: P %.1f a0 %.3f f %.3f dra %.1f ddec %.1f' % (truth['period'], truth['a0'], nb['flux_ratio'], nb['dra'], nb['ddec']))
