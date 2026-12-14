"""Figure of null_test.py: delta BIC of the best orbit against no orbit, null (no orbit) and weak orbits.  SIMULATION.
    python sample_fit/plot_null_test.py OUT_PREFIX null_test.jsonl THRESHOLD"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13, 'axes.labelsize': 15, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
prefix, path, thr = sys.argv[1], sys.argv[2], float(sys.argv[3])
rows = [json.loads(line) for line in open(path)]
groups = [('no orbit', 0.0, '0.2')] + [(r'$a_0 = %.1f$ mas' % a, a, c) for a, c in ((0.1, '#E87D20'), (0.2, '#1B6F7A'), (0.4, '#7B3F9E'))]
sel = lambda a0: np.array([r['delta_bic'] for r in rows if abs(r['a0'] - a0) < 1e-9])
LIN = 100.0                                                   # symlog: linear inside |x| < 100, logarithmic outside
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained', gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axes[0]
rng = np.random.default_rng(1)
for i, (label, a0, col) in enumerate(groups):
    v = sel(a0)
    ax.scatter(v, i + rng.uniform(-0.25, 0.25, v.size), s=16, color=col, alpha=0.8, lw=0)
    ax.text(1.2e3, i, label + '\n' + r'$n=%d$, %d above threshold' % (v.size, (v > thr).sum()), color=col, fontsize=11, va='center', ha='left')
    ax.plot([np.median(v)] * 2, [i - 0.35, i + 0.35], color='k', lw=1.5)
ax.axvline(thr, color='#C0392B', ls='--', lw=1.3)
ax.text(thr, 3.7, r'  threshold $\Delta$BIC$=%g$' % thr, color='#C0392B', fontsize=11, va='center', ha='left')
ax.set(xscale='symlog', xlim=(-100, 2e6), ylim=(-0.6, 3.9), yticks=[], xlabel=r'$\Delta\mathrm{BIC} = \chi^2_{\rm no\ orbit} - \chi^2_{\rm orbit} - 7\ln n$')
ax.xaxis.set_major_locator(matplotlib.ticker.SymmetricalLogLocator(base=10, linthresh=LIN))
ax.set_xscale('symlog', linthresh=LIN, linscale=2.0)
ax.set_xlim(-100, 2e6)
ax.invert_yaxis()
ax.set_ylim(3.9, -0.6)
ax = axes[1]
for i, (label, a0, col) in enumerate(groups):
    rr = [r for r in rows if abs(r['a0'] - a0) < 1e-9]
    ax.scatter([r['a0_over_sa0'] for r in rr], [r['P'] for r in rr], s=16, color=col, alpha=0.8, lw=0)
ax.axhline(400, color='0.5', lw=0.8, ls=':')
ax.set(xscale='log', yscale='log', xlabel=r'fitted $a_0/\sigma_{a_0}$', ylabel='fitted period [d]')
ax.text(0.97, 0.4, 'dotted: true period (400 d)', transform=ax.transAxes, fontsize=11, color='0.35', ha='right')
fig.savefig(prefix + '.png', dpi=200)
fig.savefig(prefix + '.pdf')
