"""Figure of the LSF model of gaiamock_samples: colour LSFs, the shape family and the 4 shape modes.  ASSUMED optics (see the module).
    python sample_fit/plot_lsf_model.py OUT_PREFIX"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gaiamock3plus import gaiamock_samples as gs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13, 'axes.labelsize': 15, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
x = gs._GRID01
m = np.abs(x) <= 400
fig, axes = plt.subplots(1, 3, figsize=(16, 6.0), layout='constrained')
ax = axes[0]
for nu, col, lab in ((1.20, '#C0392B', 'red star'), (1.43, '0.3', 'default'), (1.70, '#2E6FB7', 'blue star')):
    ax.plot(x[m], gs.lsf_density(nu)[m] * 1e3, color=col, lw=1.8, label=r'$\nu_{\rm eff}$ = %.2f $\mu$m$^{-1}$ (%s)' % (nu, lab))
ax.set(xlabel='along scan [mas]', ylabel='LSF density [10$^{-3}$ / mas]', title='colour: redder light blurs more')
ax.legend(fontsize=10.5, loc='upper center', bbox_to_anchor=(0.5, -0.17))
ax = axes[1]
rng = np.random.default_rng(1)
nominal = gs.lsf_density(1.43)
for _ in range(12):
    ax.plot(x[m], gs.lsf_density(1.43, aberration_nm=rng.uniform(-60, 60, 3), smear_mas=rng.uniform(12, 30), tdi_mas=rng.uniform(0, 25))[m] * 1e3,
            color='#1D9E75', lw=0.8, alpha=0.6)
ax.plot(x[m], nominal[m] * 1e3, color='k', lw=2, label='nominal')
ax.plot(x[m], gs.lsf_density(1.43, gauss_sigma_mas=38.0)[m] * 1e3, color='#E87D20', lw=1.5, ls='--', label='Gaussian (outside the family)')
ax.plot([], [], color='#1D9E75', lw=0.8, label='plausible shapes (aberrations, blur)')
ax.set(xlabel='along scan [mas]', title='the shape family used to build the basis')
ax.legend(fontsize=10.5, loc='upper center', bbox_to_anchor=(0.5, -0.17))
ax = axes[2]
B = gs.lsf_basis()
for k, col in enumerate(('#534AB7', '#1D9E75', '#E87D20', '0.5')):
    ax.plot(x[m], B['density'][k][m] * 1e3, color=col, lw=1.6, label='mode %d (%.1f %% of the variation)' % (k + 1, 100 * B['explained'][k]))
ax.axhline(0, color='0.7', lw=0.8)
ax.set(xlabel='along scan [mas]', title='4 shape modes (amplitude 1 = typical)')
ax.legend(fontsize=10.5, loc='upper center', bbox_to_anchor=(0.5, -0.17))
fig.savefig(sys.argv[1] + '.png', dpi=200)
fig.savefig(sys.argv[1] + '.pdf')
