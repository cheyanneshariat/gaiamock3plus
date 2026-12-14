"""Why the period search on the samples works: circular-orbit periodograms of the raw window centroids (with the neighbor's pull) and of
the deblended centroids (neighbor modelled), for one system.  SIMULATION.
    python sample_fit/plot_periodogram.py RHO F SEED OUT_PREFIX"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import one_system as os1
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
gm, gs = os1.gm, os1.gs
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13, 'axes.labelsize': 15, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
rho, f, seed, prefix = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cf = gm.read_in_C_functions()
d, nb, prior, truth = os1.make_system(rho, f, seed, cf)
sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
best, info = gs.search_samples(d, cf, prior=sp)
grid = np.exp(np.linspace(np.log(10), np.log(1e4), 3000))
fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, layout='constrained')
for ax, (label, arrays) in zip(axes, (('raw window centroids (neighbor pull included)', gs.window_centroids(d)),
                                       ('deblended centroids (neighbor modelled from the samples)', gs.deblended_centroids(d, info['no_orbit']['p'])))):
    chi2 = np.array([gm.get_astrometric_chi2(*arrays, P, 0.0, 0.0, cf)[0] for P in grid])
    ax.plot(grid, (chi2.max() - chi2) / 1e3, color='#1B6F7A', lw=1)
    ax.axvline(truth['period'], color='#C0392B', ls='--', lw=1.2, label='true period, %.0f d' % truth['period'])
    ax.set(xscale='log', ylabel=r'$\chi^2$ improvement [10$^3$]')
    ax.set_title(label, fontsize=13)
    ax.legend(loc='upper left')
axes[1].set_xlabel('trial period [d] (circular orbit)')
fig.savefig(prefix + '.png', dpi=200)
print('search: P %.1f, a0 %.3f +- %.3f' % (best['p'][5], best['a0_mas'], best['sigma_a0_mas']))
